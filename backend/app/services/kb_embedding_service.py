import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from app import config
from app.models.knowledge_base_indexing import EmbeddingConfigSnapshot, ProvisionedModelManifest
from app.models.knowledge_base_processing import ProcessedChunkRecord
from app.services import kb_chunking_service, kb_tokenizer_service

_REQUIRED_MODEL_FILES = (
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "1_Pooling/config.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)


class EmbeddingError(Exception):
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


def get_model_dir(model_base_dir: Optional[str] = None, model_id: Optional[str] = None) -> str:
    base = model_base_dir or config.KB_EMBEDDING_MODEL_DIR
    mid = (model_id or config.KB_EMBEDDING_MODEL_ID).replace("/", "_")
    return os.path.join(base, mid)


def serialize_embedding_input(chunk: ProcessedChunkRecord) -> str:
    return kb_chunking_service.assemble_embedding_input(chunk.contextual_prefix, chunk.source_text)


def compute_embedding_input_hash(serialized_input: str) -> str:
    return hashlib.sha256(serialized_input.encode("utf-8")).hexdigest()


def default_embedding_config(
    batch_size: Optional[int] = None,
    device: Optional[str] = None,
) -> EmbeddingConfigSnapshot:
    bs = config.KB_EMBEDDING_BATCH_SIZE if batch_size is None else batch_size
    dev = config.KB_EMBEDDING_DEVICE if device is None else device
    if bs <= 0:
        raise EmbeddingError(f"batch_size must be positive, got {bs}.")
    if dev not in ("cpu", "cuda"):
        raise EmbeddingError(f"Unsupported device {dev!r}; expected 'cpu' or 'cuda'.")
    return EmbeddingConfigSnapshot(
        model_id=config.KB_EMBEDDING_MODEL_ID,
        revision=config.KB_EMBEDDING_MODEL_REVISION,
        pooling_mode="cls",
        embedding_dimension=config.KB_EMBEDDING_DIM,
        dtype="float32",
        normalize_embeddings=True,
        l2_norm_tolerance=config.KB_EMBEDDING_NORM_TOLERANCE,
        query_instruction=config.KB_QUERY_INSTRUCTION,
        similarity_metric="cosine",
        batch_size=bs,
        device=dev,
    )


def validate_embedding_vectors(
    vectors: np.ndarray,
    expected_count: int,
    expected_dim: int = 384,
    l2_norm_tolerance: float = 1e-5,
) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (expected_count, expected_dim):
        raise EmbeddingError(
            f"Invalid embedding shape {arr.shape}; expected ({expected_count}, {expected_dim})."
        )
    if expected_count == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        raise EmbeddingError("Generated embeddings contain NaN or infinite values.")
    norms = np.linalg.norm(arr, axis=1)
    if np.any(norms <= 0.0):
        raise EmbeddingError("Generated embeddings contain zero-magnitude vector(s).")
    max_err = float(np.max(np.abs(norms - 1.0)))
    if max_err > l2_norm_tolerance:
        raise EmbeddingError(
            f"Embedding L2 norm error {max_err:.3e} exceeds tolerance {l2_norm_tolerance:.3e}."
        )
    return arr


def _dependency_versions() -> Tuple[Tuple[str, str], ...]:
    versions: List[Tuple[str, str]] = []
    for pkg in ("torch", "sentence_transformers", "transformers", "tokenizers", "chromadb", "numpy"):
        try:
            mod = __import__(pkg)
            versions.append((pkg, str(getattr(mod, "__version__", "unknown"))))
        except Exception:
            versions.append((pkg, "unavailable"))
    return tuple(versions)


def provision_embedding_model(
    model_base_dir: Optional[str] = None,
    tokenizer_base_dir: Optional[str] = None,
    model_id: Optional[str] = None,
    revision: Optional[str] = None,
) -> ProvisionedModelManifest:
    from huggingface_hub import hf_hub_download

    mid = model_id or config.KB_EMBEDDING_MODEL_ID
    rev = revision or config.KB_EMBEDDING_MODEL_REVISION
    base_dir = model_base_dir or config.KB_EMBEDDING_MODEL_DIR
    os.makedirs(base_dir, exist_ok=True)
    dest_dir = get_model_dir(base_dir, mid)
    staging_dir = tempfile.mkdtemp(prefix="model_stage_", dir=base_dir)
    try:
        asset_hashes: List[Tuple[str, str]] = []
        total_bytes = 0
        for rel in _REQUIRED_MODEL_FILES:
            downloaded = hf_hub_download(repo_id=mid, filename=rel, revision=rev)
            target_file = os.path.join(staging_dir, *rel.split("/"))
            os.makedirs(os.path.dirname(target_file), exist_ok=True)
            shutil.copy2(downloaded, target_file)
            if not os.path.isfile(target_file) or os.path.getsize(target_file) <= 0:
                raise EmbeddingError(f"Downloaded model asset is empty or missing: {rel}")
            total_bytes += os.path.getsize(target_file)
            asset_hashes.append((rel, _sha256_file(target_file)))

        with open(os.path.join(staging_dir, "config.json"), "r", encoding="utf-8") as f:
            m_cfg = json.load(f)
        with open(os.path.join(staging_dir, "1_Pooling", "config.json"), "r", encoding="utf-8") as f:
            p_cfg = json.load(f)

        dim = int(p_cfg.get("word_embedding_dimension", 0))
        if dim != config.KB_EMBEDDING_DIM:
            raise EmbeddingError(f"Model dimension {dim} != expected {config.KB_EMBEDDING_DIM}.")
        if not bool(p_cfg.get("pooling_mode_cls_token", False)):
            raise EmbeddingError("Expected pooling_mode_cls_token=True for BGE model.")
        max_len = int(m_cfg.get("max_position_embeddings", 0))
        if max_len < config.KB_CHUNK_HARD_MAX_TOKENS:
            raise EmbeddingError(
                f"Model max_position_embeddings ({max_len}) < hard_max_tokens ({config.KB_CHUNK_HARD_MAX_TOKENS})."
            )

        tok_sha = dict(asset_hashes)["tokenizer.json"]
        try:
            off_tok = kb_tokenizer_service.load_offline_tokenizer(tokenizer_base_dir, mid, rev)
            if off_tok.metadata.tokenizer_asset_sha256 != tok_sha:
                raise EmbeddingError(
                    "Provisioned model tokenizer.json SHA-256 differs from Phase 5B tokenizer asset."
                )
        except kb_tokenizer_service.TokenizerProvisionError:
            pass

        manifest = ProvisionedModelManifest(
            model_id=mid,
            revision=rev,
            asset_hashes=tuple(sorted(asset_hashes)),
            model_config_sha256=dict(asset_hashes)["config.json"],
            tokenizer_asset_sha256=tok_sha,
            pooling_mode="cls",
            embedding_dimension=dim,
            max_seq_length=max_len,
            dependency_versions=_dependency_versions(),
            total_bytes=total_bytes,
            provisioning_status="ready",
            provisioned_at_utc=datetime.now(timezone.utc),
        )
        with open(os.path.join(staging_dir, "model_manifest.json"), "w", encoding="utf-8") as mf:
            mf.write(manifest.model_dump_json(indent=2) + "\n")

        backup_dir = os.path.join(base_dir, ".prev_model_stage")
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


def verify_provisioned_model(
    model_base_dir: Optional[str] = None,
    tokenizer_base_dir: Optional[str] = None,
    expected_model_id: Optional[str] = None,
    expected_revision: Optional[str] = None,
) -> Tuple[str, ProvisionedModelManifest]:
    mid = expected_model_id or config.KB_EMBEDDING_MODEL_ID
    rev = expected_revision or config.KB_EMBEDDING_MODEL_REVISION
    model_dir = get_model_dir(model_base_dir, mid)
    manifest_path = os.path.join(model_dir, "model_manifest.json")
    if not os.path.isfile(manifest_path):
        raise EmbeddingError(
            f"Provisioned embedding model missing at {model_dir!r}. Run 'python -m app.kb_cli provision-model' first."
        )
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = ProvisionedModelManifest.model_validate(json.load(f))
    if manifest.model_id != mid or manifest.revision != rev:
        raise EmbeddingError(
            f"Model manifest mismatch: found ({manifest.model_id}, {manifest.revision}), expected ({mid}, {rev})."
        )
    for rel, expected_sha in manifest.asset_hashes:
        fpath = os.path.join(model_dir, *rel.split("/"))
        if not os.path.isfile(fpath):
            raise EmbeddingError(f"Missing provisioned model asset: {rel}")
        if _sha256_file(fpath) != expected_sha:
            raise EmbeddingError(f"Corrupted model asset (SHA-256 mismatch): {rel}")

    off_tok = kb_tokenizer_service.load_offline_tokenizer(tokenizer_base_dir, mid, rev)
    if off_tok.metadata.tokenizer_asset_sha256 != manifest.tokenizer_asset_sha256:
        raise EmbeddingError("Phase 5B tokenizer asset does not match provisioned embedding model.")
    return model_dir, manifest


class LocalEmbeddingEngine:
    def __init__(
        self,
        model: Any,
        manifest: ProvisionedModelManifest,
        emb_config: EmbeddingConfigSnapshot,
        offline_tokenizer: kb_tokenizer_service.OfflineTokenizer,
    ) -> None:
        self._model = model
        self.manifest = manifest
        self.config = emb_config
        self.tokenizer = offline_tokenizer

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.config.embedding_dimension), dtype=np.float32)
        for idx, t in enumerate(texts):
            if not t or not t.strip():
                raise EmbeddingError(f"Empty document input at batch index {idx}.")
            toks = self.tokenizer.count_tokens(t, add_special_tokens=True)
            if toks > config.KB_CHUNK_HARD_MAX_TOKENS:
                raise EmbeddingError(
                    f"Document input at index {idx} has {toks} tokens > hard_max {config.KB_CHUNK_HARD_MAX_TOKENS}."
                )

        import torch

        all_batches: List[np.ndarray] = []
        bs = self.config.batch_size
        with torch.inference_mode():
            for start in range(0, len(texts), bs):
                batch = list(texts[start : start + bs])
                vecs = self._model.encode(
                    batch,
                    batch_size=bs,
                    normalize_embeddings=self.config.normalize_embeddings,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                validated = validate_embedding_vectors(
                    vecs,
                    expected_count=len(batch),
                    expected_dim=self.config.embedding_dimension,
                    l2_norm_tolerance=self.config.l2_norm_tolerance,
                )
                all_batches.append(validated)
        return np.vstack(all_batches)

    def embed_query(self, query_text: str) -> Tuple[np.ndarray, int]:
        q = query_text.strip()
        if not q:
            raise EmbeddingError("Query text cannot be empty.")
        full_q = f"{self.config.query_instruction}{q}" if self.config.query_instruction else q
        q_tokens = self.tokenizer.count_tokens(full_q, add_special_tokens=True)
        if q_tokens > self.manifest.max_seq_length:
            raise EmbeddingError(
                f"Query exceeds model max_seq_length ({q_tokens} > {self.manifest.max_seq_length}); refusal instead of truncation."
            )

        import torch

        with torch.inference_mode():
            vec = self._model.encode(
                [full_q],
                batch_size=1,
                normalize_embeddings=self.config.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        validated = validate_embedding_vectors(
            vec,
            expected_count=1,
            expected_dim=self.config.embedding_dimension,
            l2_norm_tolerance=self.config.l2_norm_tolerance,
        )
        return validated[0], q_tokens


def load_offline_embedding_engine(
    model_base_dir: Optional[str] = None,
    tokenizer_base_dir: Optional[str] = None,
    batch_size: Optional[int] = None,
    device: Optional[str] = None,
) -> LocalEmbeddingEngine:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"

    emb_cfg = default_embedding_config(batch_size=batch_size, device=device)
    model_dir, manifest = verify_provisioned_model(
        model_base_dir,
        tokenizer_base_dir,
        emb_cfg.model_id,
        emb_cfg.revision,
    )
    off_tok = kb_tokenizer_service.load_offline_tokenizer(
        tokenizer_base_dir, emb_cfg.model_id, emb_cfg.revision
    )

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_dir,
        device=emb_cfg.device,
        trust_remote_code=False,
        local_files_only=True,
    )
    model.eval()
    actual_dim = int(model.get_sentence_embedding_dimension())
    if actual_dim != emb_cfg.embedding_dimension:
        raise EmbeddingError(
            f"Loaded model dimension {actual_dim} != configured {emb_cfg.embedding_dimension}."
        )
    if int(model.max_seq_length) < config.KB_CHUNK_HARD_MAX_TOKENS:
        raise EmbeddingError(
            f"Loaded model max_seq_length {model.max_seq_length} < {config.KB_CHUNK_HARD_MAX_TOKENS}."
        )
    return LocalEmbeddingEngine(model, manifest, emb_cfg, off_tok)
