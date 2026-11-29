import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from app import config
from app.models.knowledge_base_retrieval import ProvisionedRerankerManifest

RERANKER_VERSION = "1.0.0"

_REQUIRED_RERANKER_FILES = (
    "config.json",
    "model.safetensors",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


class RerankerError(Exception):
    pass


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(65536)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def get_reranker_dir(
    model_base_dir: Optional[str] = None,
    model_id: Optional[str] = None,
) -> str:
    base = model_base_dir or config.KB_EMBEDDING_MODEL_DIR
    mid = (model_id or config.KB_RERANKER_MODEL_ID).replace("/", "_")
    return os.path.join(base, mid)


def _dependency_versions() -> Tuple[Tuple[str, str], ...]:
    out: List[Tuple[str, str]] = []
    for pkg in ("torch", "transformers", "tokenizers", "safetensors"):
        try:
            mod = __import__(pkg)
            out.append((pkg, str(getattr(mod, "__version__", "unknown"))))
        except Exception:
            out.append((pkg, "unavailable"))
    return tuple(out)


def provision_reranker_model(
    model_base_dir: Optional[str] = None,
    model_id: Optional[str] = None,
    revision: Optional[str] = None,
) -> ProvisionedRerankerManifest:
    from huggingface_hub import hf_hub_download

    mid = model_id or config.KB_RERANKER_MODEL_ID
    rev = revision or config.KB_RERANKER_MODEL_REVISION
    base_dir = model_base_dir or config.KB_EMBEDDING_MODEL_DIR
    os.makedirs(base_dir, exist_ok=True)
    dest_dir = get_reranker_dir(base_dir, mid)
    staging_dir = tempfile.mkdtemp(prefix="reranker_stage_", dir=base_dir)
    try:
        asset_hashes: List[Tuple[str, str]] = []
        total_bytes = 0
        for rel in _REQUIRED_RERANKER_FILES:
            downloaded = hf_hub_download(repo_id=mid, filename=rel, revision=rev)
            target_file = os.path.join(staging_dir, *rel.split("/"))
            os.makedirs(os.path.dirname(target_file), exist_ok=True)
            shutil.copy2(downloaded, target_file)
            if not os.path.isfile(target_file) or os.path.getsize(target_file) <= 0:
                raise RerankerError(f"Downloaded reranker asset is empty or missing: {rel}")
            total_bytes += os.path.getsize(target_file)
            asset_hashes.append((rel, _sha256_file(target_file)))

        with open(os.path.join(staging_dir, "config.json"), "r", encoding="utf-8") as f:
            m_cfg = json.load(f)
        with open(os.path.join(staging_dir, "tokenizer_config.json"), "r", encoding="utf-8") as f:
            t_cfg = json.load(f)

        arch = str((m_cfg.get("architectures") or ["unknown"])[0])
        max_len = int(t_cfg.get("model_max_length") or config.KB_RERANKER_MAX_TOKENS)
        tok_sha = dict(asset_hashes)["tokenizer.json"]

        manifest = ProvisionedRerankerManifest(
            model_id=mid,
            revision=rev,
            architecture=arch,
            max_seq_length=min(max_len, config.KB_RERANKER_MAX_TOKENS),
            asset_hashes=tuple(sorted(asset_hashes)),
            tokenizer_asset_sha256=tok_sha,
            dependency_versions=_dependency_versions(),
            total_bytes=total_bytes,
            provisioning_status="ready",
            provisioned_at_utc=datetime.now(timezone.utc),
        )
        with open(os.path.join(staging_dir, "reranker_manifest.json"), "w", encoding="utf-8") as mf:
            mf.write(manifest.model_dump_json(indent=2) + "\n")

        backup_dir = os.path.join(base_dir, ".prev_reranker_stage")
        if os.path.exists(backup_dir):
            shutil.rmtree(backup_dir, ignore_errors=True)
        try:
            if os.path.exists(dest_dir):
                os.replace(dest_dir, backup_dir)
            os.replace(staging_dir, dest_dir)
            if os.path.exists(backup_dir):
                shutil.rmtree(backup_dir, ignore_errors=True)
        except Exception:
            if not os.path.exists(dest_dir) and os.path.exists(backup_dir):
                os.replace(backup_dir, dest_dir)
            raise
        return manifest
    finally:
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)


def verify_provisioned_reranker(
    model_base_dir: Optional[str] = None,
    expected_model_id: Optional[str] = None,
    expected_revision: Optional[str] = None,
) -> Tuple[str, ProvisionedRerankerManifest]:
    mid = expected_model_id or config.KB_RERANKER_MODEL_ID
    rev = expected_revision or config.KB_RERANKER_MODEL_REVISION
    dest_dir = get_reranker_dir(model_base_dir, mid)
    m_path = os.path.join(dest_dir, "reranker_manifest.json")
    if not os.path.isfile(m_path):
        raise RerankerError(
            f"Provisioned reranker missing at {dest_dir!r}. Run 'python -m app.kb_cli provision-reranker' first."
        )
    with open(m_path, "r", encoding="utf-8") as f:
        manifest = ProvisionedRerankerManifest.model_validate(json.load(f))
    if manifest.model_id != mid or manifest.revision != rev:
        raise RerankerError(
            f"Reranker manifest mismatch: ({manifest.model_id}, {manifest.revision}) != ({mid}, {rev})."
        )
    for rel, expected_sha in manifest.asset_hashes:
        fpath = os.path.join(dest_dir, *rel.split("/"))
        if not os.path.isfile(fpath):
            raise RerankerError(f"Missing reranker asset: {rel}")
        if _sha256_file(fpath) != expected_sha:
            raise RerankerError(f"Corrupted reranker asset (SHA-256 mismatch): {rel}")
    return dest_dir, manifest


class LocalRerankerEngine:
    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        manifest: ProvisionedRerankerManifest,
        batch_size: int = 8,
        device: str = "cpu",
    ) -> None:
        self._tokenizer = tokenizer
        self._model = model
        self.manifest = manifest
        self.batch_size = batch_size
        self.device = device

    def _build_passage_windows(self, query: str, passage: str) -> List[str]:
        q_ids = self._tokenizer.encode(query, add_special_tokens=False)
        p_ids = self._tokenizer.encode(passage, add_special_tokens=False)
        overhead = 4
        avail = self.manifest.max_seq_length - len(q_ids) - overhead
        if avail < 32:
            raise RerankerError("Query leaves insufficient pair-input budget for reranker passage.")
        if len(p_ids) <= avail:
            return [passage]

        step = max(16, avail - 32)
        windows: List[str] = []
        idx = 0
        while idx < len(p_ids):
            sub_ids = p_ids[idx : idx + avail]
            win_txt = self._tokenizer.decode(sub_ids, skip_special_tokens=True).strip()
            if win_txt:
                windows.append(win_txt)
            if idx + avail >= len(p_ids):
                break
            idx += step
            if len(windows) >= 4:
                break
        return windows if windows else [passage]

    def score_pairs(self, query: str, passages: Sequence[str]) -> List[Tuple[float, int]]:
        if not passages:
            return []
        flat_pairs: List[Tuple[str, str]] = []
        cand_spans: List[Tuple[int, int]] = []
        for p in passages:
            wins = self._build_passage_windows(query, p)
            s_idx = len(flat_pairs)
            for w in wins:
                flat_pairs.append((query, w))
            cand_spans.append((s_idx, len(flat_pairs)))

        import torch

        order = sorted(range(len(flat_pairs)), key=lambda idx: len(flat_pairs[idx][1]))
        all_scores: List[float] = [0.0] * len(flat_pairs)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                batch_idx = order[start : start + self.batch_size]
                batch_pairs = [flat_pairs[idx] for idx in batch_idx]
                q_list = [bp[0] for bp in batch_pairs]
                p_list = [bp[1] for bp in batch_pairs]
                encoded = self._tokenizer(
                    q_list,
                    p_list,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                )
                if encoded["input_ids"].shape[1] > self.manifest.max_seq_length:
                    raise RerankerError(
                        f"Pair input length {encoded['input_ids'].shape[1]} exceeds max_seq_length {self.manifest.max_seq_length}."
                    )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                logits = self._model(**encoded, return_dict=True).logits.view(-1).float().cpu().numpy()
                if logits.shape != (len(batch_pairs),):
                    raise RerankerError(f"Unexpected reranker output shape {logits.shape}.")
                if not np.all(np.isfinite(logits)):
                    raise RerankerError("Reranker produced non-finite logit values.")
                for b_i, x in zip(batch_idx, logits):
                    all_scores[b_i] = float(x)

        results: List[Tuple[float, int]] = []
        for s_idx, e_idx in cand_spans:
            win_scores = all_scores[s_idx:e_idx]
            results.append((max(win_scores), len(win_scores)))
        return results


def load_offline_reranker(
    model_base_dir: Optional[str] = None,
    batch_size: Optional[int] = None,
    device: Optional[str] = None,
) -> LocalRerankerEngine:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"

    bs = config.KB_RERANKER_BATCH_SIZE if batch_size is None else batch_size
    dev = config.KB_RERANKER_DEVICE if device is None else device
    if bs <= 0:
        raise RerankerError(f"batch_size must be positive, got {bs}.")
    if dev not in ("cpu", "cuda"):
        raise RerankerError(f"Unsupported reranker device {dev!r}.")

    model_dir, manifest = verify_provisioned_reranker(model_base_dir)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    model.to(dev)
    model.eval()
    return LocalRerankerEngine(tok, model, manifest, batch_size=bs, device=dev)
