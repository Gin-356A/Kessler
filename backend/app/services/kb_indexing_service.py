import ctypes
import gc
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:  # Optional vector store dependency
    chromadb = None  # type: ignore[assignment]
    Settings = None  # type: ignore[assignment,misc]

from app import config
from app.models.knowledge_base import PermissionStatus
from app.models.knowledge_base_indexing import (
    DiagnosticSearchMatch,
    DiagnosticSearchResult,
    EmbeddingConfigSnapshot,
    IndexBuildStats,
    IndexExclusionSummary,
    IndexManifest,
    IndexValidationReport,
    ProvisionedModelManifest,
)
from app.models.knowledge_base_processing import ExtractionQualityState, ProcessedChunkRecord
from app.services import kb_embedding_service, kb_processing_service, kb_tokenizer_service, knowledge_base_service

INDEX_SCHEMA_VERSION = "1.0.0"
INDEX_ALGORITHM_VERSION = "1.0.0"


class IndexingError(Exception):
    pass


class ConcurrentIndexingError(IndexingError):
    pass


def _persistent_chroma_client(gen_dir: str) -> Any:
    if chromadb is None or Settings is None:
        raise IndexingError("Optional dependency 'chromadb' is not installed.")
    return chromadb.PersistentClient(path=gen_dir, settings=Settings(anonymized_telemetry=False))


def _get_peak_rss_mb() -> float:
    if os.name != "nt":
        return 0.0
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PMC),
            ctypes.c_ulong,
        ]
        h_proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total


def _close_chroma_client(client: Any) -> None:
    try:
        sys_obj = getattr(client, "_system", None)
        if sys_obj is not None and hasattr(sys_obj, "stop"):
            sys_obj.stop()
    except Exception:
        pass
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    del client
    gc.collect()


def _acquire_index_lock(chroma_dir: str) -> str:
    os.makedirs(chroma_dir, exist_ok=True)
    lock_path = os.path.join(chroma_dir, ".indexing.lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()}\n")
        return lock_path
    except FileExistsError as exc:
        raise ConcurrentIndexingError(f"Another indexing job holds lock {lock_path!r}.") from exc


def _release_index_lock(lock_path: str) -> None:
    if os.path.exists(lock_path):
        try:
            os.remove(lock_path)
        except OSError:
            pass


def _atomic_write_json(target_path: str, payload_str: str) -> None:
    parent = os.path.dirname(target_path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".idx_tmp_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload_str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _admit_eligible_chunks(
    sources_path: Optional[str],
    kb_base_dir: Optional[str],
    manifest_path: Optional[str],
    processed_dir: Optional[str],
    tokenizer_dir: Optional[str],
) -> Tuple[str, str, List[Tuple[ProcessedChunkRecord, str, str]], List[IndexExclusionSummary], str]:
    base_dir = kb_base_dir or config.KB_BASE_DIR
    proc_dir = processed_dir or config.KB_PROCESSED_DIR
    proc_report = kb_processing_service.validate_processed_corpus_offline(
        sources_path=sources_path,
        kb_base_dir=base_dir,
        manifest_path=manifest_path,
        processed_dir=proc_dir,
        tokenizer_dir=tokenizer_dir,
    )
    if not proc_report.ready_for_indexing:
        raise IndexingError(f"Processed corpus is not ready for indexing: {proc_report.blockers}")

    sources = knowledge_base_service.load_approved_sources(sources_path)
    src_perm_map = {s.doc_id: s.usage_permissions.automated_indexing for s in sources}
    off_tok = kb_tokenizer_service.load_offline_tokenizer(tokenizer_dir)

    chunks_path = os.path.join(proc_dir, "active", "chunks.jsonl")
    admitted: List[Tuple[ProcessedChunkRecord, str, str]] = []
    excl_counts: Counter[str] = Counter()

    with open(chunks_path, "r", encoding="utf-8") as cf:
        for ln in cf:
            if not ln.strip():
                continue
            ch = ProcessedChunkRecord.model_validate_json(ln)
            if src_perm_map.get(ch.doc_id) != PermissionStatus.ALLOWED:
                excl_counts["PERMISSION_NOT_ALLOWED"] += 1
                continue
            if ch.usage_permissions.automated_indexing != PermissionStatus.ALLOWED:
                excl_counts["CHUNK_PERMISSION_NOT_ALLOWED"] += 1
                continue
            if ch.quality_state == ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED:
                if ch.indexing_eligible:
                    raise IndexingError(
                        f"Inconsistent chunk {ch.chunk_id}: MANUAL_INTERPRETATION_REQUIRED marked indexing_eligible=True."
                    )
                excl_counts["MANUAL_INTERPRETATION_REQUIRED"] += 1
                continue
            if not ch.indexing_eligible:
                excl_counts["INELIGIBLE_CHUNK"] += 1
                continue

            serialized = kb_embedding_service.serialize_embedding_input(ch)
            tok_cnt = off_tok.count_tokens(serialized, add_special_tokens=True)
            if tok_cnt != ch.token_count:
                raise IndexingError(
                    f"Tokenizer count mismatch for chunk {ch.chunk_id}: {tok_cnt} != {ch.token_count}."
                )
            if tok_cnt > config.KB_CHUNK_HARD_MAX_TOKENS:
                raise IndexingError(
                    f"Chunk {ch.chunk_id} exceeds hard_max_tokens ({tok_cnt} > {config.KB_CHUNK_HARD_MAX_TOKENS})."
                )
            inp_hash = kb_embedding_service.compute_embedding_input_hash(serialized)
            admitted.append((ch, serialized, inp_hash))

    if not admitted:
        raise IndexingError("Zero eligible chunks admitted for indexing.")

    digest_items = [(ch.chunk_id, ch.chunk_content_hash, inp_hash) for ch, _, inp_hash in admitted]
    eligible_sha = hashlib.sha256(repr(digest_items).encode("utf-8")).hexdigest()
    exclusions = [IndexExclusionSummary(reason=k, count=v) for k, v in sorted(excl_counts.items())]
    return proc_report.corpus_version, proc_report.processing_id, admitted, exclusions, eligible_sha


def compute_index_id(
    corpus_version: str,
    processing_id: str,
    eligible_chunks_sha256: str,
    model_manifest: ProvisionedModelManifest,
    emb_config: EmbeddingConfigSnapshot,
    collection_name: str,
) -> str:
    payload = (
        INDEX_SCHEMA_VERSION,
        INDEX_ALGORITHM_VERSION,
        corpus_version,
        processing_id,
        eligible_chunks_sha256,
        model_manifest.model_id,
        model_manifest.revision,
        model_manifest.asset_hashes,
        model_manifest.tokenizer_asset_sha256,
        emb_config.pooling_mode,
        emb_config.embedding_dimension,
        emb_config.dtype,
        emb_config.normalize_embeddings,
        emb_config.l2_norm_tolerance,
        emb_config.query_instruction,
        emb_config.similarity_metric,
        collection_name,
    )
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()[:16]


def _build_chroma_metadata(
    ch: ProcessedChunkRecord,
    inp_hash: str,
    index_id: str,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "chunk_id": ch.chunk_id,
        "doc_id": ch.doc_id,
        "doc_version": ch.doc_version,
        "source_authority": ch.source_authority.value,
        "document_type": ch.document_type,
        "chunk_content_hash": ch.chunk_content_hash,
        "embedding_input_hash": inp_hash,
        "corpus_version": ch.corpus_version,
        "processing_id": ch.processing_id,
        "index_id": index_id,
        "quality_state": ch.quality_state.value,
        "indexing_eligible": bool(ch.indexing_eligible),
        "artifact_sha256": ch.artifact_sha256,
    }
    if ch.page_start is not None:
        meta["page_start"] = int(ch.page_start)
    if ch.page_end is not None:
        meta["page_end"] = int(ch.page_end)
    return meta


def _load_active_generation_pointer(chroma_dir: str) -> Optional[Tuple[str, IndexManifest]]:
    ptr_path = os.path.join(chroma_dir, "active_generation.json")
    if not os.path.isfile(ptr_path):
        return None
    with open(ptr_path, "r", encoding="utf-8") as f:
        ptr = json.load(f)
    gen_name = ptr.get("active_generation")
    if not gen_name:
        return None
    gen_dir = os.path.join(chroma_dir, "generations", gen_name)
    m_path = os.path.join(gen_dir, "index_manifest.json")
    if not os.path.isfile(m_path):
        return None
    with open(m_path, "r", encoding="utf-8") as mf:
        return gen_name, IndexManifest.model_validate(json.load(mf))


def _collect_reusable_embeddings(
    chroma_dir: str,
    model_manifest: ProvisionedModelManifest,
    emb_cfg: EmbeddingConfigSnapshot,
    collection_name: str,
    admitted: Sequence[Tuple[ProcessedChunkRecord, str, str]],
) -> Dict[str, np.ndarray]:
    active = _load_active_generation_pointer(chroma_dir)
    if active is None:
        return {}
    gen_name, prev_manifest = active
    if (
        prev_manifest.model_manifest.model_id != model_manifest.model_id
        or prev_manifest.model_manifest.revision != model_manifest.revision
        or prev_manifest.model_manifest.asset_hashes != model_manifest.asset_hashes
        or prev_manifest.embedding_config.pooling_mode != emb_cfg.pooling_mode
        or prev_manifest.embedding_config.embedding_dimension != emb_cfg.embedding_dimension
        or prev_manifest.embedding_config.normalize_embeddings != emb_cfg.normalize_embeddings
        or prev_manifest.embedding_config.l2_norm_tolerance != emb_cfg.l2_norm_tolerance
    ):
        return {}

    wanted = {ch.chunk_id: (ch.chunk_content_hash, inp_hash) for ch, _, inp_hash in admitted}
    gen_dir = os.path.join(chroma_dir, "generations", gen_name)
    client = _persistent_chroma_client(gen_dir)
    reused: Dict[str, np.ndarray] = {}
    try:
        col = client.get_collection(name=collection_name, embedding_function=None)
        total = col.count()
        step = 200
        for offset in range(0, total, step):
            batch = col.get(limit=step, offset=offset, include=["embeddings", "metadatas"])
            ids = batch.get("ids") or []
            embs = batch.get("embeddings")
            metas = batch.get("metadatas") or []
            if embs is None:
                continue
            for idx, cid in enumerate(ids):
                if cid not in wanted:
                    continue
                meta = metas[idx] if idx < len(metas) else None
                if not isinstance(meta, dict):
                    continue
                exp_ch_hash, exp_inp_hash = wanted[cid]
                if (
                    meta.get("chunk_content_hash") == exp_ch_hash
                    and meta.get("embedding_input_hash") == exp_inp_hash
                ):
                    try:
                        vec = kb_embedding_service.validate_embedding_vectors(
                            np.asarray([embs[idx]], dtype=np.float32),
                            expected_count=1,
                            expected_dim=emb_cfg.embedding_dimension,
                            l2_norm_tolerance=emb_cfg.l2_norm_tolerance,
                        )[0]
                        reused[cid] = vec
                    except Exception:
                        continue
    except Exception:
        return {}
    finally:
        _close_chroma_client(client)
    return reused


def build_vector_index(
    rebuild: bool = False,
    batch_size: Optional[int] = None,
    device: Optional[str] = None,
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    processed_dir: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
    model_base_dir: Optional[str] = None,
    chroma_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
    engine_override: Optional[kb_embedding_service.LocalEmbeddingEngine] = None,
) -> IndexManifest:
    t_build0 = time.perf_counter()
    c_dir = chroma_dir or config.KB_CHROMA_DIR
    col_name = collection_name or config.KB_CHROMA_COLLECTION_NAME
    os.makedirs(os.path.join(c_dir, "generations"), exist_ok=True)

    corpus_version, proc_id, admitted, exclusions, eligible_sha = _admit_eligible_chunks(
        sources_path, kb_base_dir, manifest_path, processed_dir, tokenizer_dir
    )

    t_load0 = time.perf_counter()
    engine = (
        engine_override
        if engine_override is not None
        else kb_embedding_service.load_offline_embedding_engine(
            model_base_dir=model_base_dir,
            tokenizer_base_dir=tokenizer_dir,
            batch_size=batch_size,
            device=device,
        )
    )
    t_load = time.perf_counter() - t_load0

    index_id = compute_index_id(
        corpus_version, proc_id, eligible_sha, engine.manifest, engine.config, col_name
    )

    if not rebuild:
        active = _load_active_generation_pointer(c_dir)
        if active is not None and active[1].index_id == index_id:
            val_rep = validate_index_offline(
                sources_path=sources_path,
                kb_base_dir=kb_base_dir,
                manifest_path=manifest_path,
                processed_dir=processed_dir,
                tokenizer_dir=tokenizer_dir,
                model_base_dir=model_base_dir,
                chroma_dir=c_dir,
                collection_name=col_name,
            )
            if val_rep.valid:
                return active[1]

    lock_path = _acquire_index_lock(c_dir)
    gen_name = f"gen_{index_id}_{uuid.uuid4().hex[:8]}"
    gen_dir = os.path.join(c_dir, "generations", gen_name)
    try:
        reused_map: Dict[str, np.ndarray] = (
            {}
            if rebuild
            else _collect_reusable_embeddings(
                c_dir, engine.manifest, engine.config, col_name, admitted
            )
        )

        to_embed: List[Tuple[int, str]] = []
        vectors: List[Optional[np.ndarray]] = [None] * len(admitted)
        for idx, (ch, serialized, _) in enumerate(admitted):
            if ch.chunk_id in reused_map:
                vectors[idx] = reused_map[ch.chunk_id]
            else:
                to_embed.append((idx, serialized))

        t_emb0 = time.perf_counter()
        if to_embed:
            gen_texts = [item[1] for item in to_embed]
            gen_vecs = engine.embed_documents(gen_texts)
            for pos, (orig_idx, _) in enumerate(to_embed):
                vectors[orig_idx] = gen_vecs[pos]
        t_emb = time.perf_counter() - t_emb0

        ordered_vecs = np.vstack([v for v in vectors if v is not None]).astype(np.float32)
        kb_embedding_service.validate_embedding_vectors(
            ordered_vecs,
            expected_count=len(admitted),
            expected_dim=engine.config.embedding_dimension,
            l2_norm_tolerance=engine.config.l2_norm_tolerance,
        )

        t_write0 = time.perf_counter()
        os.makedirs(gen_dir, exist_ok=True)
        client = _persistent_chroma_client(gen_dir)
        try:
            col = client.get_or_create_collection(
                name=col_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )
            bs = engine.config.batch_size
            for start in range(0, len(admitted), bs):
                end = min(len(admitted), start + bs)
                batch_ids = [admitted[i][0].chunk_id for i in range(start, end)]
                batch_embs = [ordered_vecs[i].tolist() for i in range(start, end)]
                batch_metas = [
                    _build_chroma_metadata(admitted[i][0], admitted[i][2], index_id)
                    for i in range(start, end)
                ]
                col.add(ids=batch_ids, embeddings=batch_embs, metadatas=batch_metas)
            actual_cnt = col.count()
            del col
        finally:
            _close_chroma_client(client)
        t_write = time.perf_counter() - t_write0

        if actual_cnt != len(admitted):
            raise IndexingError(
                f"Persisted ChromaDB count {actual_cnt} != expected eligible count {len(admitted)}."
            )

        per_doc: Dict[str, int] = dict(Counter(ch.doc_id for ch, _, _ in admitted))
        total_sec = time.perf_counter() - t_build0
        emb_rate = (len(to_embed) / t_emb) if t_emb > 0.0 and to_embed else 0.0
        idx_bytes = _dir_size_bytes(gen_dir)

        stats = IndexBuildStats(
            eligible_chunks=len(admitted),
            excluded_chunks=sum(e.count for e in exclusions),
            newly_generated_embeddings=len(to_embed),
            reused_embeddings=len(admitted) - len(to_embed),
            indexed_records=actual_cnt,
            failed_records=0,
            model_load_seconds=t_load,
            embedding_seconds=t_emb,
            index_write_seconds=t_write,
            total_build_seconds=total_sec,
            embeddings_per_second=emb_rate,
            model_size_bytes=engine.manifest.total_bytes,
            index_size_bytes=idx_bytes,
            peak_rss_mb=_get_peak_rss_mb(),
        )
        manifest = IndexManifest(
            schema_version=INDEX_SCHEMA_VERSION,
            index_algorithm_version=INDEX_ALGORITHM_VERSION,
            index_id=index_id,
            corpus_version=corpus_version,
            processing_id=proc_id,
            eligible_chunks_sha256=eligible_sha,
            active_generation=gen_name,
            collection_name=col_name,
            distance_metric="cosine",
            model_manifest=engine.manifest,
            embedding_config=engine.config,
            expected_count=len(admitted),
            actual_count=actual_cnt,
            per_doc_counts=per_doc,
            exclusion_summaries=tuple(exclusions),
            build_stats=stats,
            ready_for_retrieval=True,
            warnings=(),
            generated_at_utc=datetime.now(timezone.utc),
        )
        _atomic_write_json(
            os.path.join(gen_dir, "index_manifest.json"),
            manifest.model_dump_json(indent=2) + "\n",
        )
        _atomic_write_json(
            os.path.join(c_dir, "active_generation.json"),
            json.dumps({"active_generation": gen_name, "index_id": index_id}, indent=2) + "\n",
        )

        gens_root = os.path.join(c_dir, "generations")
        for entry in os.listdir(gens_root):
            if entry != gen_name:
                old_p = os.path.join(gens_root, entry)
                if os.path.isdir(old_p):
                    shutil.rmtree(old_p, ignore_errors=True)

        return manifest
    except Exception:
        if os.path.exists(gen_dir):
            shutil.rmtree(gen_dir, ignore_errors=True)
        raise
    finally:
        _release_index_lock(lock_path)


def validate_index_offline(
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    processed_dir: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
    model_base_dir: Optional[str] = None,
    chroma_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> IndexValidationReport:
    c_dir = chroma_dir or config.KB_CHROMA_DIR
    col_name = collection_name or config.KB_CHROMA_COLLECTION_NAME
    active = _load_active_generation_pointer(c_dir)
    if active is None:
        raise IndexingError("Active index generation not found. Run 'python -m app.kb_cli build-index' first.")
    gen_name, manifest = active
    if manifest.schema_version != INDEX_SCHEMA_VERSION or manifest.index_algorithm_version != INDEX_ALGORITHM_VERSION:
        raise IndexingError(f"Unsupported index schema/version: {manifest.schema_version}/{manifest.index_algorithm_version}")

    _, model_manifest = kb_embedding_service.verify_provisioned_model(model_base_dir, tokenizer_dir)
    emb_cfg = kb_embedding_service.default_embedding_config(
        batch_size=manifest.embedding_config.batch_size,
        device=manifest.embedding_config.device,
    )
    corpus_version, proc_id, admitted, _, eligible_sha = _admit_eligible_chunks(
        sources_path, kb_base_dir, manifest_path, processed_dir, tokenizer_dir
    )
    expected_index_id = compute_index_id(
        corpus_version, proc_id, eligible_sha, model_manifest, emb_cfg, col_name
    )

    blockers: List[str] = []
    if manifest.index_id != expected_index_id:
        blockers.append(f"STALE_INDEX_ID: stored={manifest.index_id} expected={expected_index_id}")

    expected_by_id = {
        ch.chunk_id: _build_chroma_metadata(ch, inp_hash, manifest.index_id)
        for ch, _, inp_hash in admitted
    }

    gen_dir = os.path.join(c_dir, "generations", gen_name)
    client = _persistent_chroma_client(gen_dir)
    seen_ids: List[str] = []
    meta_mismatches = 0
    vec_errors = 0
    cold_ms: Optional[float] = None
    warm_ms: Optional[float] = None
    sample_vec: Optional[List[float]] = None

    try:
        col = client.get_collection(name=col_name, embedding_function=None)
        if (col.metadata or {}).get("hnsw:space") != "cosine":
            blockers.append(f"INVALID_DISTANCE_METRIC:{(col.metadata or {}).get('hnsw:space')}")
        total = col.count()
        step = 200
        for offset in range(0, total, step):
            batch = col.get(limit=step, offset=offset, include=["embeddings", "metadatas"])
            ids = batch.get("ids") or []
            embs = batch.get("embeddings")
            metas = batch.get("metadatas") or []
            for idx, cid in enumerate(ids):
                seen_ids.append(cid)
                exp_meta = expected_by_id.get(cid)
                got_meta = metas[idx] if idx < len(metas) else None
                if exp_meta is None or not isinstance(got_meta, dict):
                    meta_mismatches += 1
                else:
                    for k, v in exp_meta.items():
                        if got_meta.get(k) != v:
                            meta_mismatches += 1
                            break
                if embs is None or idx >= len(embs):
                    vec_errors += 1
                else:
                    try:
                        v_arr = kb_embedding_service.validate_embedding_vectors(
                            np.asarray([embs[idx]], dtype=np.float32),
                            expected_count=1,
                            expected_dim=emb_cfg.embedding_dimension,
                            l2_norm_tolerance=emb_cfg.l2_norm_tolerance,
                        )
                        if sample_vec is None:
                            sample_vec = v_arr[0].tolist()
                    except Exception:
                        vec_errors += 1

        if sample_vec is not None:
            t0 = time.perf_counter()
            q1 = col.query(query_embeddings=[sample_vec], n_results=min(5, max(1, total)), include=["distances"])
            cold_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            q2 = col.query(query_embeddings=[sample_vec], n_results=min(5, max(1, total)), include=["distances"])
            warm_ms = (time.perf_counter() - t1) * 1000.0
            q_ids = (q1.get("ids") or [[]])[0]
            q_dists = (q1.get("distances") or [[]])[0]
            if not q_ids or float(q_dists[0]) > 1e-4:
                blockers.append("SELF_MATCH_QUERY_FAILED")
        del col
    finally:
        _close_chroma_client(client)

    seen_set = set(seen_ids)
    expected_set = set(expected_by_id.keys())
    missing_cnt = len(expected_set - seen_set)
    unexpected_cnt = len(seen_set - expected_set)
    dup_cnt = len(seen_ids) - len(seen_set)
    if dup_cnt > 0:
        blockers.append(f"DUPLICATE_INDEX_RECORDS:{dup_cnt}")
    if missing_cnt > 0:
        blockers.append(f"MISSING_INDEX_RECORDS:{missing_cnt}")
    if unexpected_cnt > 0:
        blockers.append(f"UNEXPECTED_INDEX_RECORDS:{unexpected_cnt}")
    if meta_mismatches > 0:
        blockers.append(f"METADATA_MISMATCHES:{meta_mismatches}")
    if vec_errors > 0:
        blockers.append(f"VECTOR_VALIDATION_ERRORS:{vec_errors}")

    return IndexValidationReport(
        index_id=manifest.index_id,
        valid=len(blockers) == 0,
        corpus_version=corpus_version,
        processing_id=proc_id,
        active_generation=gen_name,
        expected_count=len(expected_by_id),
        actual_count=len(seen_ids),
        missing_ids_count=missing_cnt,
        unexpected_ids_count=unexpected_cnt,
        metadata_mismatch_count=meta_mismatches,
        vector_error_count=vec_errors,
        blockers=tuple(blockers),
        warnings=manifest.warnings,
        cold_query_ms=cold_ms,
        warm_query_ms=warm_ms,
    )


def get_index_manifest(chroma_dir: Optional[str] = None) -> IndexManifest:
    c_dir = chroma_dir or config.KB_CHROMA_DIR
    active = _load_active_generation_pointer(c_dir)
    if active is None:
        raise IndexingError("Active index generation not found.")
    return active[1]


def diagnostic_search(
    query_text: str,
    top_k: int = 5,
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    processed_dir: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
    model_base_dir: Optional[str] = None,
    chroma_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
    engine_override: Optional[kb_embedding_service.LocalEmbeddingEngine] = None,
) -> DiagnosticSearchResult:
    if top_k <= 0 or top_k > 50:
        raise IndexingError("top_k must be between 1 and 50.")
    c_dir = chroma_dir or config.KB_CHROMA_DIR
    proc_dir = processed_dir or config.KB_PROCESSED_DIR
    col_name = collection_name or config.KB_CHROMA_COLLECTION_NAME

    val_report = validate_index_offline(
        sources_path=sources_path,
        kb_base_dir=kb_base_dir,
        manifest_path=manifest_path,
        processed_dir=proc_dir,
        tokenizer_dir=tokenizer_dir,
        model_base_dir=model_base_dir,
        chroma_dir=c_dir,
        collection_name=col_name,
    )
    if not val_report.valid:
        raise IndexingError(f"Index validation failed; refusing query: {val_report.blockers}")

    engine = (
        engine_override
        if engine_override is not None
        else kb_embedding_service.load_offline_embedding_engine(
            model_base_dir=model_base_dir,
            tokenizer_base_dir=tokenizer_dir,
        )
    )
    q_vec, q_tokens = engine.embed_query(query_text)

    chunks_by_id: Dict[str, ProcessedChunkRecord] = {}
    with open(os.path.join(proc_dir, "active", "chunks.jsonl"), "r", encoding="utf-8") as cf:
        for ln in cf:
            if ln.strip():
                ch = ProcessedChunkRecord.model_validate_json(ln)
                chunks_by_id[ch.chunk_id] = ch

    gen_dir = os.path.join(c_dir, "generations", val_report.active_generation)
    client = _persistent_chroma_client(gen_dir)
    matches: List[DiagnosticSearchMatch] = []
    t_q0 = time.perf_counter()
    try:
        col = client.get_collection(name=col_name, embedding_function=None)
        res = col.query(
            query_embeddings=[q_vec.tolist()],
            n_results=min(top_k, max(1, val_report.actual_count)),
            include=["distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        for cid, dist in zip(ids, dists):
            ch = chunks_by_id.get(cid)
            if ch is None:
                continue
            d_val = float(dist)
            sim_val = 1.0 - d_val
            matches.append(
                DiagnosticSearchMatch(
                    chunk_id=ch.chunk_id,
                    doc_id=ch.doc_id,
                    title=ch.title,
                    source_authority=ch.source_authority.value,
                    page_start=ch.page_start,
                    page_end=ch.page_end,
                    heading_path=ch.heading_path,
                    cosine_distance=d_val,
                    cosine_similarity=sim_val,
                    source_text_preview=ch.source_text[:200].replace("\n", " "),
                    quality_state=ch.quality_state.value,
                    indexing_eligible=ch.indexing_eligible,
                )
            )
        del col
    finally:
        _close_chroma_client(client)
    q_ms = (time.perf_counter() - t_q0) * 1000.0

    return DiagnosticSearchResult(
        index_id=val_report.index_id,
        query=query_text,
        query_token_count=q_tokens,
        top_k=top_k,
        matches=tuple(matches),
        query_latency_ms=q_ms,
    )
