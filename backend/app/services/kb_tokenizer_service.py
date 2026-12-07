from __future__ import annotations

import hashlib
import json
import os
import shutil
from typing import List, Optional, Tuple

try:
    from tokenizers import Tokenizer
except ImportError:  # Optional RAG/KB dependency
    Tokenizer = None  # type: ignore[assignment,misc]

from app import config
from app.models.knowledge_base_processing import TokenizerMetadata


class TokenizerProvisionError(Exception):
    pass


class OfflineTokenizer:
    def __init__(self, tokenizer: Tokenizer, metadata: TokenizerMetadata) -> None:
        self._tok = tokenizer
        self.metadata = metadata

    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        enc = self._tok.encode(text, add_special_tokens=add_special_tokens)
        return len(enc.ids)

    def encode_offsets(self, text: str, add_special_tokens: bool = False) -> Tuple[List[int], List[Tuple[int, int]]]:
        enc = self._tok.encode(text, add_special_tokens=add_special_tokens)
        return list(enc.ids), [tuple(off) for off in enc.offsets]


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_tokenizer_asset_dir(
    tokenizer_base_dir: Optional[str] = None,
    model_id: Optional[str] = None,
) -> str:
    base = tokenizer_base_dir or config.KB_TOKENIZER_DIR
    mid = (model_id or config.KB_EMBEDDING_MODEL_ID).replace("/", "_")
    return os.path.join(base, mid)


def provision_tokenizer_assets(
    tokenizer_base_dir: Optional[str] = None,
    model_id: Optional[str] = None,
    revision: Optional[str] = None,
) -> TokenizerMetadata:
    from huggingface_hub import hf_hub_download

    mid = model_id or config.KB_EMBEDDING_MODEL_ID
    rev = revision or config.KB_EMBEDDING_MODEL_REVISION
    dest_dir = get_tokenizer_asset_dir(tokenizer_base_dir, mid)
    os.makedirs(dest_dir, exist_ok=True)

    required_files = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    for fname in required_files:
        downloaded = hf_hub_download(repo_id=mid, filename=fname, revision=rev)
        shutil.copy2(downloaded, os.path.join(dest_dir, fname))

    tok_json_path = os.path.join(dest_dir, "tokenizer.json")
    tok_cfg_path = os.path.join(dest_dir, "tokenizer_config.json")
    with open(tok_cfg_path, "r", encoding="utf-8") as f:
        tcfg = json.load(f)
    max_len = int(tcfg.get("model_max_length") or config.KB_EMBEDDING_MAX_TOKENS)

    if Tokenizer is None:
        raise TokenizerProvisionError("Optional dependency 'tokenizers' is required for KB tokenization.")
    tok = Tokenizer.from_file(tok_json_path)
    tok.no_truncation()
    tok.no_padding()
    overhead = len(tok.encode("", add_special_tokens=True).ids)
    asset_sha = _sha256_file(tok_json_path)

    meta = TokenizerMetadata(
        model_id=mid,
        revision=rev,
        model_max_length=max_len,
        special_tokens_overhead=overhead,
        tokenizer_asset_sha256=asset_sha,
    )
    with open(os.path.join(dest_dir, "asset_manifest.json"), "w", encoding="utf-8") as f:
        f.write(meta.model_dump_json(indent=2) + "\n")
    return meta


def load_offline_tokenizer(
    tokenizer_base_dir: Optional[str] = None,
    expected_model_id: Optional[str] = None,
    expected_revision: Optional[str] = None,
) -> OfflineTokenizer:
    mid = expected_model_id or config.KB_EMBEDDING_MODEL_ID
    rev = expected_revision or config.KB_EMBEDDING_MODEL_REVISION
    dest_dir = get_tokenizer_asset_dir(tokenizer_base_dir, mid)
    tok_json_path = os.path.join(dest_dir, "tokenizer.json")
    manifest_path = os.path.join(dest_dir, "asset_manifest.json")

    if not os.path.isfile(tok_json_path) or not os.path.isfile(manifest_path):
        raise TokenizerProvisionError(
            f"Offline tokenizer assets missing at {dest_dir!r}. Run 'python -m app.kb_cli provision-tokenizer' first."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        meta = TokenizerMetadata.model_validate(json.load(f))

    if meta.model_id != mid:
        raise TokenizerProvisionError(
            f"Tokenizer model mismatch: provisioned {meta.model_id!r}, expected {mid!r}."
        )
    if meta.revision != rev:
        raise TokenizerProvisionError(
            f"Tokenizer revision mismatch: provisioned {meta.revision!r}, expected {rev!r}."
        )
    actual_sha = _sha256_file(tok_json_path)
    if actual_sha != meta.tokenizer_asset_sha256:
        raise TokenizerProvisionError("Tokenizer asset SHA-256 verification failed.")

    if Tokenizer is None:
        raise TokenizerProvisionError("Optional dependency 'tokenizers' is required for KB tokenization.")
    tok = Tokenizer.from_file(tok_json_path)
    tok.no_truncation()
    tok.no_padding()
    return OfflineTokenizer(tok, meta)
