import hashlib
import json
import os
from datetime import datetime, timezone
from unittest.mock import patch

import chromadb
import numpy as np
import pytest
from chromadb.config import Settings

from app import config, kb_cli
from app.models.knowledge_base_indexing import ProvisionedModelManifest
from app.models.knowledge_base_processing import (
    ChunkingConfig,
    ExtractionQualityState,
    ProcessedChunkRecord,
)
from app.services import (
    kb_embedding_service,
    kb_indexing_service,
    kb_processing_service,
    kb_tokenizer_service,
)
from tests.test_knowledge_base_processing import _setup_phase5b_env


class _FakeDeterministicSentenceModel:
    def __init__(self, dim: int = 384, corrupt_next: bool = False) -> None:
        self._dim = dim
        self._corrupt_next = corrupt_next
        self.recorded_inputs = []

    def encode(self, texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            self.recorded_inputs.append(txt)
            digest = hashlib.sha256(txt.encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            vec = rng.normal(size=self._dim).astype(np.float32)
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            out[i] = vec
        if self._corrupt_next:
            out[0, 0] = np.nan
        return out


def _provision_mock_model_files(model_base_dir: str, tok_base_dir: str) -> ProvisionedModelManifest:
    tok = kb_tokenizer_service.load_offline_tokenizer(tok_base_dir)
    dest_dir = kb_embedding_service.get_model_dir(model_base_dir, config.KB_EMBEDDING_MODEL_ID)
    os.makedirs(os.path.join(dest_dir, "1_Pooling"), exist_ok=True)
    tok_src = os.path.join(
        kb_tokenizer_service.get_tokenizer_asset_dir(tok_base_dir, config.KB_EMBEDDING_MODEL_ID),
        "tokenizer.json",
    )
    tok_dst = os.path.join(dest_dir, "tokenizer.json")
    with open(tok_src, "rb") as rf, open(tok_dst, "wb") as wf:
        wf.write(rf.read())
    with open(os.path.join(dest_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"max_position_embeddings": 512}, f)
    with open(os.path.join(dest_dir, "1_Pooling", "config.json"), "w", encoding="utf-8") as f:
        json.dump({"word_embedding_dimension": 384, "pooling_mode_cls_token": True}, f)

    hashes = []
    for rel in ("config.json", "1_Pooling/config.json", "tokenizer.json"):
        p = os.path.join(dest_dir, *rel.split("/"))
        hashes.append((rel, hashlib.sha256(open(p, "rb").read()).hexdigest()))

    manifest = ProvisionedModelManifest(
        model_id=config.KB_EMBEDDING_MODEL_ID,
        revision=config.KB_EMBEDDING_MODEL_REVISION,
        asset_hashes=tuple(sorted(hashes)),
        model_config_sha256=dict(hashes)["config.json"],
        tokenizer_asset_sha256=tok.metadata.tokenizer_asset_sha256,
        pooling_mode="cls",
        embedding_dimension=384,
        max_seq_length=512,
        total_bytes=2048,
        provisioning_status="ready",
        provisioned_at_utc=datetime.now(timezone.utc),
    )
    with open(os.path.join(dest_dir, "model_manifest.json"), "w", encoding="utf-8") as mf:
        mf.write(manifest.model_dump_json(indent=2) + "\n")
    return manifest


def _setup_phase5c_env(tmp_path):
    kb_dir, sources_path, manifest_path, proc_dir, tok_dir = _setup_phase5b_env(tmp_path)
    cfg = ChunkingConfig(preferred_tokens=80, hard_max_tokens=128, overlap_tokens=16, min_tokens=10)
    kb_processing_service.process_corpus(
        chunk_cfg=cfg,
        sources_path=sources_path,
        kb_base_dir=kb_dir,
        manifest_path=manifest_path,
        processed_dir=proc_dir,
        tokenizer_dir=tok_dir,
    )
    model_dir = str(tmp_path / "kb" / "models")
    chroma_dir = str(tmp_path / "kb" / "chroma")
    model_manifest = _provision_mock_model_files(model_dir, tok_dir)
    off_tok = kb_tokenizer_service.load_offline_tokenizer(tok_dir)
    fake_model = _FakeDeterministicSentenceModel(dim=384)
    emb_cfg = kb_embedding_service.default_embedding_config(batch_size=8, device="cpu")
    engine = kb_embedding_service.LocalEmbeddingEngine(fake_model, model_manifest, emb_cfg, off_tok)
    return kb_dir, sources_path, manifest_path, proc_dir, tok_dir, model_dir, chroma_dir, engine, fake_model


class TestPhase5CEmbeddingAndIndexing:
    def test_vector_validation_query_instruction_and_truncation_guards(self, tmp_path):
        _, _, _, _, _, _, _, engine, fake_model = _setup_phase5c_env(tmp_path)

        with pytest.raises(kb_embedding_service.EmbeddingError, match="shape"):
            kb_embedding_service.validate_embedding_vectors(np.ones((1, 128), dtype=np.float32), 1, 384)
        with pytest.raises(kb_embedding_service.EmbeddingError, match="NaN"):
            v_nan = np.ones((1, 384), dtype=np.float32)
            v_nan[0, 0] = np.nan
            kb_embedding_service.validate_embedding_vectors(v_nan, 1, 384)
        with pytest.raises(kb_embedding_service.EmbeddingError, match="zero"):
            kb_embedding_service.validate_embedding_vectors(np.zeros((1, 384), dtype=np.float32), 1, 384)
        with pytest.raises(kb_embedding_service.EmbeddingError, match="L2 norm"):
            kb_embedding_service.validate_embedding_vectors(np.ones((1, 384), dtype=np.float32), 1, 384)

        with pytest.raises(kb_embedding_service.EmbeddingError, match="empty"):
            engine.embed_query("   ")
        overlong_q = " ".join(["Kessler"] * 600)
        with pytest.raises(kb_embedding_service.EmbeddingError, match="max_seq_length"):
            engine.embed_query(overlong_q)

        q_vec, q_toks = engine.embed_query("probability of collision")
        assert q_vec.shape == (384,)
        assert q_toks > 2
        assert fake_model.recorded_inputs[-1].startswith(config.KB_QUERY_INSTRUCTION)
        assert fake_model.recorded_inputs[-1].count(config.KB_QUERY_INSTRUCTION) == 1

        engine.embed_documents(["NASA Conjunction Assessment Handbook\n\nMiss distance threshold."])
        assert not fake_model.recorded_inputs[-1].startswith(config.KB_QUERY_INSTRUCTION)

    def test_build_incremental_reuse_validation_search_and_exclusions(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir, model_dir, chroma_dir, engine, _ = _setup_phase5c_env(tmp_path)

        with patch.object(config, "KB_CHUNK_HARD_MAX_TOKENS", 128), patch.object(
            config, "KB_CHUNK_PREFERRED_TOKENS", 80
        ), patch.object(config, "KB_CHUNK_OVERLAP_TOKENS", 16), patch.object(config, "KB_CHUNK_MIN_TOKENS", 10):
            im1 = kb_indexing_service.build_vector_index(
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
                model_base_dir=model_dir,
                chroma_dir=chroma_dir,
                engine_override=engine,
            )
            assert im1.ready_for_retrieval is True
            assert im1.expected_count == im1.actual_count
            assert "vallado_excluded" not in im1.per_doc_counts
            assert im1.build_stats.newly_generated_embeddings == im1.expected_count

            im2 = kb_indexing_service.build_vector_index(
                rebuild=True,
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
                model_base_dir=model_dir,
                chroma_dir=chroma_dir,
                engine_override=engine,
            )
            assert im2.index_id == im1.index_id

            val_rep = kb_indexing_service.validate_index_offline(
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
                model_base_dir=model_dir,
                chroma_dir=chroma_dir,
            )
            assert val_rep.valid is True
            assert val_rep.missing_ids_count == 0
            assert val_rep.unexpected_ids_count == 0
            assert val_rep.metadata_mismatch_count == 0
            assert val_rep.vector_error_count == 0

            sr = kb_indexing_service.diagnostic_search(
                "probability of collision",
                top_k=3,
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
                model_base_dir=model_dir,
                chroma_dir=chroma_dir,
                engine_override=engine,
            )
            assert len(sr.matches) == 3
            assert all(-1.0 <= m.cosine_similarity <= 1.0 + 1e-4 for m in sr.matches)
            assert all(m.doc_id != "vallado_excluded" for m in sr.matches)

            with patch.object(kb_embedding_service, "load_offline_embedding_engine", return_value=engine), patch.object(
                config, "KB_BASE_DIR", kb_dir
            ), patch.object(config, "KB_SOURCES_PATH", sources_path), patch.object(
                config, "KB_MANIFEST_PATH", manifest_path
            ), patch.object(config, "KB_PROCESSED_DIR", proc_dir), patch.object(
                config, "KB_TOKENIZER_DIR", tok_dir
            ), patch.object(config, "KB_EMBEDDING_MODEL_DIR", model_dir), patch.object(
                config, "KB_CHROMA_DIR", chroma_dir
            ):
                assert kb_cli.main(["validate-index"]) == 0
                assert kb_cli.main(["index-status"]) == 0
                assert kb_cli.main(["search-index", "--query", "closest approach", "--top-k", "2"]) == 0

    def test_stale_index_permission_revocation_failed_rebuild_and_locking(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir, model_dir, chroma_dir, engine, _ = _setup_phase5c_env(tmp_path)

        with patch.object(config, "KB_CHUNK_HARD_MAX_TOKENS", 128), patch.object(
            config, "KB_CHUNK_PREFERRED_TOKENS", 80
        ), patch.object(config, "KB_CHUNK_OVERLAP_TOKENS", 16), patch.object(config, "KB_CHUNK_MIN_TOKENS", 10):
            im1 = kb_indexing_service.build_vector_index(
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
                model_base_dir=model_dir,
                chroma_dir=chroma_dir,
                engine_override=engine,
            )

            bad_engine = kb_embedding_service.LocalEmbeddingEngine(
                _FakeDeterministicSentenceModel(dim=384, corrupt_next=True),
                engine.manifest,
                engine.config,
                engine.tokenizer,
            )
            with pytest.raises(kb_embedding_service.EmbeddingError, match="NaN"):
                kb_indexing_service.build_vector_index(
                    rebuild=True,
                    sources_path=sources_path,
                    kb_base_dir=kb_dir,
                    manifest_path=manifest_path,
                    processed_dir=proc_dir,
                    tokenizer_dir=tok_dir,
                    model_base_dir=model_dir,
                    chroma_dir=chroma_dir,
                    engine_override=bad_engine,
                )
            assert kb_indexing_service.get_index_manifest(chroma_dir).index_id == im1.index_id

            lock_path = os.path.join(chroma_dir, ".indexing.lock")
            with open(lock_path, "w", encoding="utf-8") as lf:
                lf.write("99999\n")
            with pytest.raises(kb_indexing_service.ConcurrentIndexingError):
                kb_indexing_service.build_vector_index(
                    rebuild=True,
                    sources_path=sources_path,
                    kb_base_dir=kb_dir,
                    manifest_path=manifest_path,
                    processed_dir=proc_dir,
                    tokenizer_dir=tok_dir,
                    model_base_dir=model_dir,
                    chroma_dir=chroma_dir,
                    engine_override=engine,
                )
            os.remove(lock_path)

            gen_dir = os.path.join(chroma_dir, "generations", im1.active_generation)
            client = chromadb.PersistentClient(path=gen_dir, settings=Settings(anonymized_telemetry=False))
            try:
                col = client.get_collection(name=im1.collection_name, embedding_function=None)
                col.delete(ids=[list(im1.per_doc_counts.keys())[0]] if False else [col.get(limit=1)["ids"][0]])
                del col
            finally:
                kb_indexing_service._close_chroma_client(client)

            val_missing = kb_indexing_service.validate_index_offline(
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
                model_base_dir=model_dir,
                chroma_dir=chroma_dir,
            )
            assert val_missing.valid is False
            assert val_missing.missing_ids_count == 1
            with pytest.raises(kb_indexing_service.IndexingError, match="refusing query"):
                kb_indexing_service.diagnostic_search(
                    "miss distance",
                    sources_path=sources_path,
                    kb_base_dir=kb_dir,
                    manifest_path=manifest_path,
                    processed_dir=proc_dir,
                    tokenizer_dir=tok_dir,
                    model_base_dir=model_dir,
                    chroma_dir=chroma_dir,
                    engine_override=engine,
                )

            src_payload = json.loads(open(sources_path, encoding="utf-8").read())
            src_payload["sources"][0]["usage_permissions"]["automated_indexing"] = "unresolved"
            open(sources_path, "w", encoding="utf-8").write(json.dumps(src_payload, indent=2))
            with pytest.raises(kb_processing_service.ProcessingError, match="not ready"):
                kb_indexing_service.validate_index_offline(
                    sources_path=sources_path,
                    kb_base_dir=kb_dir,
                    manifest_path=manifest_path,
                    processed_dir=proc_dir,
                    tokenizer_dir=tok_dir,
                    model_base_dir=model_dir,
                    chroma_dir=chroma_dir,
                )
