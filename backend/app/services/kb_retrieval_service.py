import hashlib
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:  # Optional vector store dependency
    chromadb = None  # type: ignore[assignment]
    Settings = None  # type: ignore[assignment,misc]

from app import config
from app.models.knowledge_base import PermissionStatus, SourceAuthority
from app.models.knowledge_base_processing import (
    ExtractionQualityState,
    NormalizedSourceSegment,
    ProcessedChunkRecord,
)
from app.models.knowledge_base_retrieval import (
    CitationRecord,
    EvidenceSufficiencyState,
    KnowledgeRetrievalRequest,
    KnowledgeRetrievalResponse,
    KnowledgeStatusResponse,
    ProcessedQuery,
    QueryIntent,
    RetrievalMode,
    RetrievedEvidenceItem,
)
from app.services import (
    kb_embedding_service,
    kb_indexing_service,
    kb_lexical_service,
    kb_reranker_service,
    kb_tokenizer_service,
    knowledge_base_service,
)

EVIDENCE_CONTRACT_VERSION = "1.0.0"
RETRIEVAL_ALGORITHM_VERSION = "1.1.0"

_EXCLUDED_AUTHORITY_RE = re.compile(
    r"\b(?:essb-st-u-007|vallado|spacetrack\s+report)\b", re.IGNORECASE
)
_REALTIME_OR_COMMAND_RE = re.compile(
    r"\b(?:right\s+now|fuel\s+remaining|live\s+current|upload\b.*\bcommand|approve\s+and\s+upload)\b",
    re.IGNORECASE,
)


class RetrievalError(Exception):
    pass


class RetrievalUnavailableError(RetrievalError):
    pass


class RetrievalSaturationError(RetrievalError):
    pass


@dataclass
class _RetrievalSnapshot:
    corpus_version: str
    processing_id: str
    index_id: str
    active_generation: str
    collection_name: str
    chroma_dir: str
    permissions_digest: str
    eligible_chunks_sha256: str
    chunks_by_id: Dict[str, ProcessedChunkRecord]
    segments_by_id: Dict[str, NormalizedSourceSegment]
    source_urls_by_doc: Dict[str, Optional[str]]
    bm25_index: kb_lexical_service.BM25Index
    active_refs: int = 0
    retired: bool = False


_state_lock = threading.RLock()
_init_lock = threading.Lock()
_cached_snapshot: Optional[_RetrievalSnapshot] = None
_cached_emb_engine: Optional[kb_embedding_service.LocalEmbeddingEngine] = None
_cached_rerank_engine: Optional[kb_reranker_service.LocalRerankerEngine] = None
_cached_offline_tok: Optional[kb_tokenizer_service.OfflineTokenizer] = None
_result_cache: "OrderedDict[Tuple[Any, ...], KnowledgeRetrievalResponse]" = OrderedDict()

_queue_lock = threading.Lock()
_active_queries = 0
_queued_queries = 0


def _acquire_retrieval_permit() -> None:
    global _active_queries, _queued_queries
    max_conc = config.KB_RETRIEVAL_MAX_CONCURRENT
    max_q = config.KB_RETRIEVAL_MAX_QUEUED
    timeout_s = config.KB_RETRIEVAL_QUEUE_TIMEOUT_SECONDS
    deadline = time.monotonic() + timeout_s

    with _queue_lock:
        if _active_queries < max_conc:
            _active_queries += 1
            return
        if _queued_queries >= max_q:
            raise RetrievalSaturationError("Retrieval service is saturated; try again shortly.")
        _queued_queries += 1

    try:
        while True:
            time.sleep(0.02)
            with _queue_lock:
                if _active_queries < max_conc:
                    _queued_queries -= 1
                    _active_queries += 1
                    return
                if time.monotonic() >= deadline:
                    _queued_queries -= 1
                    raise RetrievalSaturationError("Timed out waiting for retrieval inference slot.")
    except Exception:
        with _queue_lock:
            if _queued_queries > 0 and _active_queries >= max_conc:
                pass
        raise


def _release_retrieval_permit() -> None:
    global _active_queries
    with _queue_lock:
        if _active_queries > 0:
            _active_queries -= 1


def clear_retrieval_state() -> None:
    global _cached_snapshot, _cached_emb_engine, _cached_rerank_engine, _cached_offline_tok
    with _state_lock:
        _cached_snapshot = None
        _cached_emb_engine = None
        _cached_rerank_engine = None
        _cached_offline_tok = None
        _result_cache.clear()


def shutdown_retrieval_service() -> None:
    clear_retrieval_state()


def _compute_permissions_digest(sources_path: Optional[str] = None) -> Tuple[str, Dict[str, PermissionStatus], Dict[str, Optional[str]]]:
    sources = knowledge_base_service.load_approved_sources(sources_path)
    perms = sorted((s.doc_id, s.usage_permissions.automated_indexing.value, s.source_authority.value) for s in sources)
    digest = hashlib.sha256(repr(perms).encode("utf-8")).hexdigest()[:16]
    perm_map = {s.doc_id: s.usage_permissions.automated_indexing for s in sources}
    url_map = {s.doc_id: s.source_url for s in sources}
    return digest, perm_map, url_map


def _get_or_load_snapshot(
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    processed_dir: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
    model_base_dir: Optional[str] = None,
    chroma_dir: Optional[str] = None,
) -> _RetrievalSnapshot:
    global _cached_snapshot
    c_dir = chroma_dir or config.KB_CHROMA_DIR
    proc_dir = processed_dir or config.KB_PROCESSED_DIR
    perm_digest, _, url_map = _compute_permissions_digest(sources_path)

    active_ptr = kb_indexing_service._load_active_generation_pointer(c_dir)
    if active_ptr is None:
        raise RetrievalUnavailableError("Knowledge base index is not provisioned or built.")
    gen_name, idx_manifest = active_ptr

    with _state_lock:
        if (
            _cached_snapshot is not None
            and _cached_snapshot.index_id == idx_manifest.index_id
            and _cached_snapshot.active_generation == gen_name
            and _cached_snapshot.permissions_digest == perm_digest
            and _cached_snapshot.chroma_dir == c_dir
        ):
            _cached_snapshot.active_refs += 1
            return _cached_snapshot

    val_rep = kb_indexing_service.validate_index_offline(
        sources_path=sources_path,
        kb_base_dir=kb_base_dir,
        manifest_path=manifest_path,
        processed_dir=proc_dir,
        tokenizer_dir=tokenizer_dir,
        model_base_dir=model_base_dir,
        chroma_dir=c_dir,
        collection_name=idx_manifest.collection_name,
    )
    if not val_rep.valid:
        raise RetrievalUnavailableError(f"Index validation failed: {val_rep.blockers}")

    corpus_version, proc_id, admitted, _, eligible_sha = kb_indexing_service._admit_eligible_chunks(
        sources_path, kb_base_dir, manifest_path, proc_dir, tokenizer_dir
    )
    chunks = [ch for ch, _, _ in admitted]
    chunks_by_id = {ch.chunk_id: ch for ch in chunks}

    segs_by_id: Dict[str, NormalizedSourceSegment] = {}
    segs_path = os.path.join(proc_dir, "active", "segments.jsonl")
    with open(segs_path, "r", encoding="utf-8") as sf:
        for ln in sf:
            if ln.strip():
                seg = NormalizedSourceSegment.model_validate_json(ln)
                segs_by_id[seg.segment_id] = seg

    bm25 = kb_lexical_service.BM25Index(
        chunks=chunks,
        eligible_chunks_sha256=eligible_sha,
        processing_id=proc_id,
        k1=config.KB_BM25_K1,
        b=config.KB_BM25_B,
    )

    snap = _RetrievalSnapshot(
        corpus_version=corpus_version,
        processing_id=proc_id,
        index_id=idx_manifest.index_id,
        active_generation=gen_name,
        collection_name=idx_manifest.collection_name,
        chroma_dir=c_dir,
        permissions_digest=perm_digest,
        eligible_chunks_sha256=eligible_sha,
        chunks_by_id=chunks_by_id,
        segments_by_id=segs_by_id,
        source_urls_by_doc=url_map,
        bm25_index=bm25,
        active_refs=1,
    )
    with _state_lock:
        if _cached_snapshot is not None:
            _cached_snapshot.retired = True
        _cached_snapshot = snap
        _result_cache.clear()
    return snap


def _release_snapshot(snap: _RetrievalSnapshot) -> None:
    with _state_lock:
        if snap.active_refs > 0:
            snap.active_refs -= 1


def _get_engines(
    mode: RetrievalMode,
    tokenizer_dir: Optional[str] = None,
    model_base_dir: Optional[str] = None,
    emb_override: Optional[kb_embedding_service.LocalEmbeddingEngine] = None,
    rerank_override: Optional[kb_reranker_service.LocalRerankerEngine] = None,
) -> Tuple[
    kb_tokenizer_service.OfflineTokenizer,
    Optional[kb_embedding_service.LocalEmbeddingEngine],
    Optional[kb_reranker_service.LocalRerankerEngine],
]:
    global _cached_offline_tok, _cached_emb_engine, _cached_rerank_engine
    with _init_lock:
        if _cached_offline_tok is None:
            _cached_offline_tok = kb_tokenizer_service.load_offline_tokenizer(tokenizer_dir)
        tok = _cached_offline_tok

        emb = emb_override
        if emb is None and mode != RetrievalMode.LEXICAL_ONLY:
            if _cached_emb_engine is None:
                _cached_emb_engine = kb_embedding_service.load_offline_embedding_engine(
                    model_base_dir=model_base_dir,
                    tokenizer_base_dir=tokenizer_dir,
                )
            emb = _cached_emb_engine

        rr = rerank_override
        if rr is None and mode == RetrievalMode.HYBRID_RERANKED:
            if _cached_rerank_engine is None:
                _cached_rerank_engine = kb_reranker_service.load_offline_reranker(
                    model_base_dir=model_base_dir,
                )
            rr = _cached_rerank_engine

    return tok, emb, rr


def _sigmoid(x: float) -> float:
    clamped = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _serialize_reranker_passage(ch: ProcessedChunkRecord) -> str:
    headings = " > ".join(
        h for h in ch.heading_path if h.lower().strip() != ch.title.lower().strip()
    )
    if headings:
        return f"{ch.title} | {headings}\n{ch.source_text}"
    return f"{ch.title}\n{ch.source_text}"


def _concept_preference_adjustment(
    p_query: ProcessedQuery,
    ch: ProcessedChunkRecord,
) -> float:
    full = f"{' '.join(ch.heading_path)} {ch.source_text}".lower()
    adj = 0.0
    if "fragmentation_probability" in p_query.negative_concepts:
        is_frag = any(
            k in full
            for k in (
                "fragmentation probability",
                "trackable fragments",
                "fragment production",
                "exceeding a threshold number of trackable",
            )
        )
        has_pc_thresh = any(
            k in full
            for k in (
                "1e-04",
                "1e-4",
                "10-4",
                "10−4",
                "1 in 10,000",
                "mitigation threshold",
                "red threshold",
                "remediation",
            )
        )
        if is_frag and not has_pc_thresh:
            adj -= 0.18
    if "pc_threshold" in p_query.concept_tags:
        if any(
            k in full
            for k in (
                "1e-04",
                "1e-4",
                "10-4",
                "10−4",
                "1 in 10,000",
                "mitigation threshold",
                "red threshold",
                "remediation",
            )
        ):
            adj += 0.08
    if "tca_definition" in p_query.concept_tags:
        if "closest approach" in full and any(
            k in full
            for k in (
                "time of closest approach (tca)",
                "closest approach (tca)",
                "minimum separation",
                "minimum range",
                "nominal tca",
            )
        ):
            adj += 0.05
    if "handbook_appendices" in p_query.concept_tags:
        if ch.doc_id == "nasa_ca_handbook_rev2_vol2" or "appendix" in full:
            adj += 0.06
    if "model_disagreement" in p_query.concept_tags:
        if "requires_additional_validation" in full or ("disagreement" in full and "tolerance" in full):
            adj += 0.06
    return adj


def _source_preference_adjustment(intent: QueryIntent, ch: ProcessedChunkRecord) -> float:
    doc = ch.doc_id
    auth = ch.source_authority
    if intent == QueryIntent.NASA_REQUIREMENT:
        if doc == "nasa_npr_8079_1":
            return 0.05
        if auth == SourceAuthority.PRIMARY:
            return 0.02
        return 0.0
    if intent == QueryIntent.NASA_BEST_PRACTICE:
        if doc in ("nasa_ca_handbook_rev2_vol1", "nasa_ca_handbook_rev2_vol2"):
            return 0.04
        if "cara" in doc:
            return 0.02
        return 0.0
    if intent == QueryIntent.KESSLER_IMPLEMENTATION:
        if ch.doc_id == "kessler_internal_technical_reference":
            return 0.06
        return 0.0
    if intent == QueryIntent.SCIENTIFIC_METHODOLOGY:
        if auth in (SourceAuthority.PRIMARY, SourceAuthority.SUPPLEMENTARY) and doc != "kessler_internal_technical_reference":
            return 0.03
        return 0.0
    if intent == QueryIntent.MIXED:
        if ch.doc_id == "kessler_internal_technical_reference":
            return 0.03
        if auth == SourceAuthority.PRIMARY:
            return 0.03
    return 0.0


def _overlap_ratio(a: ProcessedChunkRecord, b: ProcessedChunkRecord) -> float:
    if a.chunk_content_hash == b.chunk_content_hash:
        return 1.0
    if a.doc_id != b.doc_id:
        return 0.0
    b_refs = {r.segment_id: (r.char_start, r.char_end) for r in b.segment_refs}
    shared = 0
    total_a = 0
    for r in a.segment_refs:
        total_a += max(1, r.char_end - r.char_start)
        if r.segment_id in b_refs:
            bs, be = b_refs[r.segment_id]
            inter = max(0, min(r.char_end, be) - max(r.char_start, bs))
            shared += inter
    return shared / max(1, total_a)


def _build_and_verify_citation(
    ch: ProcessedChunkRecord,
    snap: _RetrievalSnapshot,
) -> CitationRecord:
    for ref in ch.segment_refs:
        seg = snap.segments_by_id.get(ref.segment_id)
        if seg is None:
            raise RetrievalUnavailableError(f"Citation verification failed: missing segment {ref.segment_id}.")
        if ref.char_start < 0 or ref.char_end > len(seg.normalized_text) or ref.char_start >= ref.char_end:
            raise RetrievalUnavailableError(f"Citation verification failed: invalid offset on {ref.segment_id}.")
        if seg.normalized_text[ref.char_start : ref.char_end] not in ch.source_text:
            raise RetrievalUnavailableError(f"Citation verification failed: text mismatch on {ref.segment_id}.")

    clean_headings = tuple(
        h
        for h in ch.heading_path
        if "BLANK" not in h.upper() and h.lower().strip() != ch.title.lower().strip()
    )
    cit_id = hashlib.sha256(f"{ch.chunk_id}|{ch.chunk_content_hash}|{snap.index_id}".encode("utf-8")).hexdigest()[:16]
    return CitationRecord(
        citation_id=cit_id,
        chunk_id=ch.chunk_id,
        doc_id=ch.doc_id,
        doc_title=ch.title,
        doc_version=ch.doc_version,
        source_authority=ch.source_authority,
        document_type=ch.document_type,
        official_url=snap.source_urls_by_doc.get(ch.doc_id) or ch.official_url,
        resolved_artifact_url=ch.resolved_artifact_url,
        page_start=ch.page_start,
        page_end=ch.page_end,
        contributing_pages=ch.contributing_pages,
        printed_page_labels=ch.printed_page_labels,
        heading_path=clean_headings,
        section_id=ch.section_id,
        section_anchor=ch.section_anchor,
        supporting_text=ch.source_text,
        artifact_sha256=ch.artifact_sha256,
        segment_refs=ch.segment_refs,
        chunk_content_hash=ch.chunk_content_hash,
        quality_state=ch.quality_state,
        quality_warnings=ch.quality_warnings,
        corpus_version=snap.corpus_version,
        processing_id=snap.processing_id,
        index_id=snap.index_id,
        is_internal_implementation_evidence=(ch.source_authority == SourceAuthority.INTERNAL),
        usage_permissions=ch.usage_permissions,
    )


def _assess_sufficiency(
    items: Sequence[RetrievedEvidenceItem],
    p_query: ProcessedQuery,
    actual_mode: RetrievalMode,
) -> Tuple[EvidenceSufficiencyState, Tuple[str, ...]]:
    if not items:
        return EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE, ("NO_MATCHING_ELIGIBLE_EVIDENCE",)
    top = items[0]
    warns: List[str] = []
    q_norm = p_query.normalized_query
    outside_scope = bool(_EXCLUDED_AUTHORITY_RE.search(q_norm) or _REALTIME_OR_COMMAND_RE.search(q_norm))

    if top.reranker_raw_score is not None:
        if outside_scope and top.reranker_raw_score < 2.0:
            return EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE, ("QUERY_OUTSIDE_INDEXED_CORPUS_SCOPE",)
        if top.reranker_raw_score < config.KB_SUFFICIENCY_MIN_RERANK_SCORE:
            return EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE, ("RERANKER_SCORE_BELOW_RELEVANCE_FLOOR",)
        if top.reranker_raw_score < config.KB_SUFFICIENCY_LIMITED_RERANK_SCORE:
            strong_multi = (top.semantic_similarity or 0.0) >= 0.65 and (top.bm25_score or 0.0) >= 4.0
            if not strong_multi:
                warns.append("LOW_RERANKER_CONFIDENCE")
                return EvidenceSufficiencyState.LIMITED_EVIDENCE, tuple(warns)
    elif actual_mode == RetrievalMode.LEXICAL_ONLY:
        if outside_scope:
            return EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE, ("QUERY_OUTSIDE_INDEXED_CORPUS_SCOPE",)
        if (top.bm25_score or 0.0) < 2.5:
            return EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE, ("LEXICAL_SCORE_BELOW_RELEVANCE_FLOOR",)
        if (top.bm25_score or 0.0) < 5.0:
            warns.append("LOW_LEXICAL_OVERLAP")
            return EvidenceSufficiencyState.LIMITED_EVIDENCE, tuple(warns)
    else:
        if outside_scope:
            return EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE, ("QUERY_OUTSIDE_INDEXED_CORPUS_SCOPE",)
        if (top.semantic_similarity or 0.0) < 0.45 and (top.bm25_score or 0.0) < 2.5:
            return EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE, ("SIMILARITY_AND_LEXICAL_BELOW_RELEVANCE_FLOOR",)
        if (top.semantic_similarity or 0.0) < 0.55 and (top.bm25_score or 0.0) < 3.5:
            warns.append("LOW_SIMILARITY_AND_LEXICAL_OVERLAP")
            return EvidenceSufficiencyState.LIMITED_EVIDENCE, tuple(warns)

    if p_query.intent == QueryIntent.MIXED:
        auths = {it.citation.source_authority for it in items}
        if SourceAuthority.INTERNAL not in auths or SourceAuthority.PRIMARY not in auths:
            warns.append("PARTIAL_COVERAGE_FOR_MIXED_INTENT")
            return EvidenceSufficiencyState.LIMITED_EVIDENCE, tuple(warns)

    if actual_mode != RetrievalMode.HYBRID_RERANKED and any(it.citation.quality_warnings for it in items):
        warns.append("SOME_EVIDENCE_HAS_EXTRACTION_WARNINGS")

    return EvidenceSufficiencyState.SUFFICIENT_EVIDENCE, tuple(warns)


def retrieve_evidence(
    request: KnowledgeRetrievalRequest,
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    processed_dir: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
    model_base_dir: Optional[str] = None,
    chroma_dir: Optional[str] = None,
    emb_override: Optional[kb_embedding_service.LocalEmbeddingEngine] = None,
    rerank_override: Optional[kb_reranker_service.LocalRerankerEngine] = None,
    allow_rerank_fallback: bool = True,
    apply_source_and_concept_adjustments: bool = True,
    apply_overlap_dedup: bool = True,
    rerank_top_n: Optional[int] = None,
    rerank_weight: Optional[float] = None,
    rrf_weight: Optional[float] = None,
    precomputed_rerank_scores: Optional[Dict[str, Tuple[float, int]]] = None,
    diagnostics_out: Optional[Dict[str, Any]] = None,
) -> KnowledgeRetrievalResponse:
    t_total0 = time.perf_counter()
    timings: Dict[str, float] = {}
    low_memory = False
    if (os.getenv("KESSLER_LOW_MEMORY_RAG") == "1"
            and request.mode in (RetrievalMode.HYBRID_RERANKED, RetrievalMode.HYBRID_RRF)):
        from app.services.compute_metrics import memory
        # Leave room for cold model loading and the physics worker.
        if (memory()[1] or 0) < 3072:
            low_memory = True
            request = request.model_copy(update={"mode": RetrievalMode.LEXICAL_ONLY})

    _acquire_retrieval_permit()
    snap: Optional[_RetrievalSnapshot] = None
    try:
        t_snap0 = time.perf_counter()
        snap = _get_or_load_snapshot(
            sources_path=sources_path,
            kb_base_dir=kb_base_dir,
            manifest_path=manifest_path,
            processed_dir=processed_dir,
            tokenizer_dir=tokenizer_dir,
            model_base_dir=model_base_dir,
            chroma_dir=chroma_dir,
        )
        timings["snapshot_ms"] = (time.perf_counter() - t_snap0) * 1000.0

        tok, emb_engine, rerank_engine = _get_engines(
            request.mode,
            tokenizer_dir=tokenizer_dir,
            model_base_dir=model_base_dir,
            emb_override=emb_override,
            rerank_override=rerank_override,
        )

        p_query = kb_lexical_service.process_scientific_query(request.query, tok)

        if request.doc_ids:
            allowed_docs = set(snap.chunks_by_id[cid].doc_id for cid in snap.chunks_by_id)
            unknown_docs = set(request.doc_ids) - allowed_docs
            sources_all = {s.doc_id for s in knowledge_base_service.load_approved_sources(sources_path)}
            if not set(request.doc_ids).issubset(sources_all):
                raise kb_lexical_service.QueryValidationError(
                    f"Unknown doc_id filter: {sorted(set(request.doc_ids) - sources_all)}"
                )

        doc_filter: Optional[Set[str]] = set(request.doc_ids) if request.doc_ids else None
        auth_filter: Optional[Set[SourceAuthority]] = (
            set(request.source_authorities) if request.source_authorities else None
        )

        eff_top_n = config.KB_RERANKER_TOP_N if rerank_top_n is None else rerank_top_n
        eff_rr_w = config.KB_RERANKER_FUSION_WEIGHT if rerank_weight is None else rerank_weight
        eff_rrf_w = config.KB_RRF_FUSION_WEIGHT if rrf_weight is None else rrf_weight

        ranking_cfg_id = hashlib.sha256(
            repr(
                (
                    RETRIEVAL_ALGORITHM_VERSION,
                    config.KB_BM25_K1,
                    config.KB_BM25_B,
                    config.KB_RRF_K,
                    config.KB_RRF_WEIGHT_SEMANTIC,
                    config.KB_RRF_WEIGHT_LEXICAL,
                    config.KB_SEMANTIC_CANDIDATES,
                    config.KB_LEXICAL_CANDIDATES,
                    eff_top_n,
                    eff_rr_w,
                    eff_rrf_w,
                    apply_source_and_concept_adjustments,
                    apply_overlap_dedup,
                    config.KB_SUFFICIENCY_MIN_RERANK_SCORE,
                    config.KB_SUFFICIENCY_LIMITED_RERANK_SCORE,
                    config.KB_RETRIEVAL_CONTEXT_BUDGET_CHARS,
                    snap.bm25_index.lexical_index_id,
                )
            ).encode("utf-8")
        ).hexdigest()[:16]

        cache_key = (
            low_memory,
            p_query.original_query,
            p_query.normalized_query,
            tuple(sorted(doc_filter)) if doc_filter else None,
            tuple(sorted(a.value for a in auth_filter)) if auth_filter else None,
            request.top_k,
            request.mode.value,
            snap.corpus_version,
            snap.processing_id,
            snap.index_id,
            snap.active_generation,
            snap.permissions_digest,
            ranking_cfg_id,
            rerank_engine.manifest.revision if rerank_engine is not None else None,
        )

        if diagnostics_out is None:
            with _state_lock:
                cached = _result_cache.get(cache_key)
                if cached is not None:
                    cur_perm, _, _ = _compute_permissions_digest(sources_path)
                    cur_ptr = kb_indexing_service._load_active_generation_pointer(snap.chroma_dir)
                    if cur_perm == snap.permissions_digest and cur_ptr is not None and cur_ptr[1].index_id == snap.index_id:
                        _result_cache.move_to_end(cache_key)
                        return cached.model_copy(update={"served_from_cache": True})
                    _result_cache.pop(cache_key, None)

        warnings: List[str] = ["LOW_MEMORY_LEXICAL_FALLBACK"] if low_memory else []
        degraded = low_memory
        actual_mode = request.mode

        lex_ranked: List[Tuple[ProcessedChunkRecord, float]] = []
        if request.mode in (RetrievalMode.LEXICAL_ONLY, RetrievalMode.HYBRID_RRF, RetrievalMode.HYBRID_RERANKED):
            t_lex0 = time.perf_counter()
            lex_ranked = snap.bm25_index.search(
                p_query.lexical_terms,
                top_k=config.KB_LEXICAL_CANDIDATES,
                doc_ids=doc_filter,
                source_authorities=auth_filter,
            )
            timings["bm25_ms"] = (time.perf_counter() - t_lex0) * 1000.0

        sem_ranked: List[Tuple[ProcessedChunkRecord, float, float]] = []
        if request.mode in (RetrievalMode.SEMANTIC_ONLY, RetrievalMode.HYBRID_RRF, RetrievalMode.HYBRID_RERANKED):
            assert emb_engine is not None
            t_qemb0 = time.perf_counter()
            q_vec, _ = emb_engine.embed_query(p_query.semantic_query)
            timings["query_embed_ms"] = (time.perf_counter() - t_qemb0) * 1000.0

            t_sem0 = time.perf_counter()
            gen_dir = os.path.join(snap.chroma_dir, "generations", snap.active_generation)
            where_clauses: List[Dict[str, Any]] = []
            if doc_filter:
                where_clauses.append({"doc_id": {"$in": sorted(doc_filter)}})
            if auth_filter:
                where_clauses.append({"source_authority": {"$in": sorted(a.value for a in auth_filter)}})
            where_arg: Optional[Dict[str, Any]] = None
            if len(where_clauses) == 1:
                where_arg = where_clauses[0]
            elif len(where_clauses) > 1:
                where_arg = {"$and": where_clauses}

            eligible_filtered_cnt = sum(
                1
                for ch in snap.chunks_by_id.values()
                if (doc_filter is None or ch.doc_id in doc_filter)
                and (auth_filter is None or ch.source_authority in auth_filter)
            )
            if eligible_filtered_cnt > 0:
                if chromadb is None or Settings is None:
                    raise RetrievalUnavailableError("Optional dependency 'chromadb' is not installed.")
                client = chromadb.PersistentClient(path=gen_dir, settings=Settings(anonymized_telemetry=False))
                try:
                    col = client.get_collection(name=snap.collection_name, embedding_function=None)
                    n_res = min(config.KB_SEMANTIC_CANDIDATES, eligible_filtered_cnt)
                    res = col.query(
                        query_embeddings=[q_vec.tolist()],
                        n_results=n_res,
                        where=where_arg,
                        include=["distances"],
                    )
                    c_ids = (res.get("ids") or [[]])[0]
                    c_dists = (res.get("distances") or [[]])[0]
                    for cid, dist in zip(c_ids, c_dists):
                        ch = snap.chunks_by_id.get(cid)
                        if ch is None:
                            raise RetrievalUnavailableError(f"ChromaDB returned non-admitted chunk {cid!r}.")
                        d_val = float(dist)
                        sim_val = max(-1.0, min(1.0, 1.0 - d_val))
                        sem_ranked.append((ch, d_val, sim_val))
                    del col
                finally:
                    kb_indexing_service._close_chroma_client(client)
            timings["semantic_ms"] = (time.perf_counter() - t_sem0) * 1000.0

        t_rrf0 = time.perf_counter()
        rrf_k = config.KB_RRF_K
        w_sem = config.KB_RRF_WEIGHT_SEMANTIC
        w_lex = config.KB_RRF_WEIGHT_LEXICAL
        cand_map: Dict[str, Dict[str, Any]] = {}

        for rank_s, (ch, dist, sim) in enumerate(sem_ranked, start=1):
            entry = cand_map.setdefault(ch.chunk_id, {"ch": ch})
            entry["sem_rank"] = rank_s
            entry["sem_dist"] = dist
            entry["sem_sim"] = sim

        for rank_l, (ch, b_score) in enumerate(lex_ranked, start=1):
            entry = cand_map.setdefault(ch.chunk_id, {"ch": ch})
            entry["lex_rank"] = rank_l
            entry["bm25"] = b_score

        pool: List[Dict[str, Any]] = []
        for cid, entry in cand_map.items():
            s_part = (w_sem / (rrf_k + entry["sem_rank"])) if "sem_rank" in entry else 0.0
            l_part = (w_lex / (rrf_k + entry["lex_rank"])) if "lex_rank" in entry else 0.0
            rrf_val = s_part + l_part
            entry["rrf"] = rrf_val
            pool.append(entry)

        pool.sort(key=lambda e: (-e["rrf"], e["ch"].chunk_id))
        timings["rrf_ms"] = (time.perf_counter() - t_rrf0) * 1000.0

        rerank_pool = pool[:eff_top_n]
        if diagnostics_out is not None:
            diagnostics_out["semantic_ids"] = [ch.chunk_id for ch, _, _ in sem_ranked]
            diagnostics_out["bm25_ids"] = [ch.chunk_id for ch, _ in lex_ranked]
            diagnostics_out["union_ids"] = [e["ch"].chunk_id for e in pool]
            diagnostics_out["rrf_top_n_ids"] = [e["ch"].chunk_id for e in rerank_pool]

        if actual_mode == RetrievalMode.HYBRID_RERANKED and rerank_pool and rerank_engine is not None:
            t_rr0 = time.perf_counter()
            try:
                if precomputed_rerank_scores is not None:
                    missing_entries = [e for e in rerank_pool if e["ch"].chunk_id not in precomputed_rerank_scores]
                    if missing_entries:
                        m_passages = [_serialize_reranker_passage(e["ch"]) for e in missing_entries]
                        m_scores = rerank_engine.score_pairs(p_query.normalized_query, m_passages)
                        for entry, sc_pair in zip(missing_entries, m_scores):
                            precomputed_rerank_scores[entry["ch"].chunk_id] = sc_pair
                    for entry in rerank_pool:
                        raw_sc, win_cnt = precomputed_rerank_scores[entry["ch"].chunk_id]
                        entry["rerank_raw"] = raw_sc
                        entry["rerank_wins"] = win_cnt
                else:
                    passages = [_serialize_reranker_passage(e["ch"]) for e in rerank_pool]
                    rr_scores = rerank_engine.score_pairs(p_query.normalized_query, passages)
                    for entry, (raw_sc, win_cnt) in zip(rerank_pool, rr_scores):
                        entry["rerank_raw"] = raw_sc
                        entry["rerank_wins"] = win_cnt
            except Exception as exc:
                if not allow_rerank_fallback:
                    raise RetrievalUnavailableError(f"Reranker inference failed: {exc}") from exc
                degraded = True
                actual_mode = RetrievalMode.HYBRID_RRF
                warnings.append(f"RERANKER_FALLBACK_TO_RRF: {exc}")
            timings["rerank_ms"] = (time.perf_counter() - t_rr0) * 1000.0

        t_sel0 = time.perf_counter()
        if any("rerank_raw" in e for e in rerank_pool):
            max_rrf = ((w_sem + w_lex) / (rrf_k + 1)) if (w_sem + w_lex) > 0.0 else 1.0
            for entry in rerank_pool:
                rr_prob = _sigmoid(entry["rerank_raw"]) if "rerank_raw" in entry else 0.0
                rrf_norm = min(1.0, entry["rrf"] / max_rrf)
                if apply_source_and_concept_adjustments:
                    adj = _source_preference_adjustment(p_query.intent, entry["ch"]) + _concept_preference_adjustment(
                        p_query, entry["ch"]
                    )
                else:
                    adj = 0.0
                entry["adj"] = adj
                entry["final"] = (eff_rr_w * rr_prob) + (eff_rrf_w * rrf_norm) + adj
            rerank_pool.sort(key=lambda e: (-e["final"], -e["rrf"], e["ch"].chunk_id))
            ordered_cands = rerank_pool
        else:
            for entry in pool:
                if apply_source_and_concept_adjustments:
                    adj = (
                        _source_preference_adjustment(p_query.intent, entry["ch"])
                        + _concept_preference_adjustment(p_query, entry["ch"])
                    ) * 0.01
                else:
                    adj = 0.0
                entry["adj"] = adj
                entry["final"] = entry["rrf"] + adj
            pool.sort(key=lambda e: (-e["final"], e["ch"].chunk_id))
            ordered_cands = pool

        if diagnostics_out is not None:
            diagnostics_out["rerank_output_ids"] = [e["ch"].chunk_id for e in ordered_cands]

        selected_items: List[RetrievedEvidenceItem] = []
        selected_chunks: List[ProcessedChunkRecord] = []
        used_chars = 0
        omitted_cnt = 0
        budget = config.KB_RETRIEVAL_CONTEXT_BUDGET_CHARS

        for entry in ordered_cands:
            ch: ProcessedChunkRecord = entry["ch"]
            if apply_overlap_dedup and any(_overlap_ratio(ch, prev) >= 0.6 for prev in selected_chunks):
                continue
            cit = _build_and_verify_citation(ch, snap)
            c_len = len(ch.source_text)
            if len(selected_items) >= request.top_k:
                break
            if selected_items and (used_chars + c_len) > budget:
                omitted_cnt += 1
                warnings.append("CONTEXT_BUDGET_LIMIT_REACHED")
                continue
            used_chars += c_len
            selected_chunks.append(ch)
            ev_id = hashlib.sha256(f"{snap.index_id}|{ch.chunk_id}|{len(selected_items)+1}".encode("utf-8")).hexdigest()[:16]
            selected_items.append(
                RetrievedEvidenceItem(
                    evidence_id=ev_id,
                    rank=len(selected_items) + 1,
                    chunk_id=ch.chunk_id,
                    semantic_rank=entry.get("sem_rank"),
                    semantic_distance=entry.get("sem_dist"),
                    semantic_similarity=entry.get("sem_sim"),
                    lexical_rank=entry.get("lex_rank"),
                    bm25_score=entry.get("bm25"),
                    rrf_score=entry.get("rrf"),
                    reranker_raw_score=entry.get("rerank_raw"),
                    reranker_windows_scored=entry.get("rerank_wins", 0),
                    source_preference_adjustment=entry.get("adj", 0.0),
                    final_score=entry["final"],
                    citation=cit,
                )
            )
        timings["selection_citation_ms"] = (time.perf_counter() - t_sel0) * 1000.0

        cur_perm_after, _, _ = _compute_permissions_digest(sources_path)
        cur_ptr_after = kb_indexing_service._load_active_generation_pointer(snap.chroma_dir)
        if cur_perm_after != snap.permissions_digest or cur_ptr_after is None or cur_ptr_after[1].index_id != snap.index_id:
            raise RetrievalUnavailableError("Knowledge base permissions or active generation changed during retrieval.")

        suff_state, suff_warns = _assess_sufficiency(selected_items, p_query, actual_mode)
        if suff_state == EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE:
            selected_items = []
        warnings.extend(suff_warns)
        timings["total_ms"] = (time.perf_counter() - t_total0) * 1000.0

        resp = KnowledgeRetrievalResponse(
            evidence_contract_version=EVIDENCE_CONTRACT_VERSION,
            original_query=p_query.original_query,
            normalized_query=p_query.normalized_query,
            query_intent=p_query.intent,
            actual_retrieval_mode=actual_mode,
            sufficiency_state=suff_state,
            degraded=degraded,
            warnings=tuple(dict.fromkeys(warnings)),
            evidence_items=tuple(selected_items),
            omitted_relevant_count=omitted_cnt,
            corpus_version=snap.corpus_version,
            processing_id=snap.processing_id,
            index_id=snap.index_id,
            ranking_config_id=ranking_cfg_id,
            embedding_model_id=config.KB_EMBEDDING_MODEL_ID,
            reranker_model_id=rerank_engine.manifest.model_id if rerank_engine is not None else None,
            timings_ms=timings,
            served_from_cache=False,
        )
        if not degraded and config.KB_RETRIEVAL_CACHE_MAX_SIZE > 0:
            with _state_lock:
                _result_cache[cache_key] = resp
                _result_cache.move_to_end(cache_key)
                while len(_result_cache) > config.KB_RETRIEVAL_CACHE_MAX_SIZE:
                    _result_cache.popitem(last=False)
        return resp
    finally:
        if snap is not None:
            _release_snapshot(snap)
        _release_retrieval_permit()


def get_retrieval_status(
    sources_path: Optional[str] = None,
    chroma_dir: Optional[str] = None,
    model_base_dir: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
) -> KnowledgeStatusResponse:
    c_dir = chroma_dir or config.KB_CHROMA_DIR
    m_dir = model_base_dir or config.KB_EMBEDDING_MODEL_DIR
    emb_prov = os.path.isfile(os.path.join(kb_embedding_service.get_model_dir(m_dir), "model_manifest.json"))
    rr_prov = os.path.isfile(os.path.join(kb_reranker_service.get_reranker_dir(m_dir), "reranker_manifest.json"))
    active_ptr = kb_indexing_service._load_active_generation_pointer(c_dir)
    models_loaded = _cached_emb_engine is not None

    if active_ptr is None:
        return KnowledgeStatusResponse(
            state="unavailable" if not emb_prov else "provisioned",
            embedding_model_provisioned=emb_prov,
            reranker_model_provisioned=rr_prov,
            models_loaded=models_loaded,
            warnings=("ACTIVE_INDEX_NOT_FOUND",),
        )

    _, idx_manifest = active_ptr
    warns: List[str] = []
    state = "ready" if emb_prov else "unavailable"
    if not rr_prov:
        warns.append("RERANKER_NOT_PROVISIONED")
        if state == "ready":
            state = "degraded"
    if _cached_snapshot is not None and _cached_snapshot.index_id != idx_manifest.index_id:
        state = "stale"
        warns.append("SNAPSHOT_INDEX_ID_MISMATCH")

    return KnowledgeStatusResponse(
        state=state,
        corpus_version=idx_manifest.corpus_version,
        processing_id=idx_manifest.processing_id,
        index_id=idx_manifest.index_id,
        embedding_model_provisioned=emb_prov,
        reranker_model_provisioned=rr_prov,
        models_loaded=models_loaded,
        eligible_chunks_count=idx_manifest.actual_count,
        warnings=tuple(warns),
    )
