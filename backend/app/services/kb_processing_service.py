import hashlib
import json
import os
import shutil
import statistics
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from app import config
from app.models.knowledge_base import (
    DocumentMetadataRecord,
    DocumentValidationStatus,
    PermissionStatus,
    SourceAuthority,
)
from app.models.knowledge_base_processing import (
    ChunkingConfig,
    ContentKind,
    DocumentQualityReport,
    DuplicatePassageGroup,
    ExtractionQualityState,
    NormalizedSourceSegment,
    ProcessedChunkRecord,
    ProcessedCorpusManifest,
    ProcessingQualityReport,
)
from app.services import kb_chunking_service, kb_extraction_service, kb_tokenizer_service, knowledge_base_service

PROCESSING_SCHEMA_VERSION = "1.0.0"


class ProcessingError(Exception):
    pass


class ConcurrentProcessingError(ProcessingError):
    pass


def default_chunking_config() -> ChunkingConfig:
    return ChunkingConfig(
        preferred_tokens=config.KB_CHUNK_PREFERRED_TOKENS,
        hard_max_tokens=config.KB_CHUNK_HARD_MAX_TOKENS,
        overlap_tokens=config.KB_CHUNK_OVERLAP_TOKENS,
        min_tokens=config.KB_CHUNK_MIN_TOKENS,
    )


def compute_processing_id(
    eligible_docs: Sequence[DocumentMetadataRecord],
    tokenizer_meta,
    chunk_cfg: ChunkingConfig,
) -> str:
    doc_part = sorted(
        (
            d.doc_id,
            d.version_identity,
            d.sha256,
            d.usage_permissions.automated_indexing.value,
            tuple((c.relative_path, c.sha256) for c in d.chapter_artifacts),
        )
        for d in eligible_docs
    )
    payload = (
        PROCESSING_SCHEMA_VERSION,
        kb_extraction_service.EXTRACTION_VERSION,
        kb_extraction_service.NORMALIZATION_VERSION,
        kb_chunking_service.CHUNKING_VERSION,
        tokenizer_meta.model_id,
        tokenizer_meta.revision,
        tokenizer_meta.tokenizer_asset_sha256,
        chunk_cfg.model_dump(mode="json"),
        doc_part,
    )
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()[:16]


def _acquire_writer_lock(processed_dir: str) -> str:
    os.makedirs(processed_dir, exist_ok=True)
    lock_path = os.path.join(processed_dir, ".processing.lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()}\n")
        return lock_path
    except FileExistsError as exc:
        raise ConcurrentProcessingError(f"Another processing job holds lock {lock_path!r}.") from exc


def _release_writer_lock(lock_path: str) -> None:
    if os.path.exists(lock_path):
        try:
            os.remove(lock_path)
        except OSError:
            pass


def _admit_eligible_documents(
    sources_path: Optional[str],
    kb_base_dir: Optional[str],
    manifest_path: Optional[str],
) -> Tuple[str, List[DocumentMetadataRecord], List[str], List[str]]:
    base_dir = kb_base_dir or config.KB_BASE_DIR
    readiness = knowledge_base_service.validate_corpus_offline(sources_path, base_dir, manifest_path)
    sources = knowledge_base_service.load_approved_sources(sources_path)
    src_map = {s.doc_id: s for s in sources}

    if not readiness.primary_ready:
        raise ProcessingError(
            f"Mandatory primary/internal corpus is not ready: {'; '.join(readiness.primary_blockers)}"
        )

    eligible: List[DocumentMetadataRecord] = []
    excluded: List[str] = []
    for doc in readiness.documents:
        src = src_map.get(doc.doc_id)
        if src is None:
            excluded.append(doc.doc_id)
            continue
        if (
            doc.validation_status == DocumentValidationStatus.VALIDATED_ACTIVE
            and doc.indexing_eligible
            and src.usage_permissions.automated_indexing == PermissionStatus.ALLOWED
            and doc.sha256 is not None
            and doc.relative_path is not None
        ):
            eligible.append(doc)
        else:
            excluded.append(doc.doc_id)

    if not eligible:
        raise ProcessingError("No indexing-eligible validated documents found.")

    return readiness.corpus_version, eligible, excluded, list(readiness.supplementary_warnings)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(65536)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def process_corpus(
    rebuild: bool = False,
    chunk_cfg: Optional[ChunkingConfig] = None,
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    processed_dir: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
) -> ProcessingQualityReport:
    t0 = time.perf_counter()
    base_dir = kb_base_dir or config.KB_BASE_DIR
    proc_dir = processed_dir or config.KB_PROCESSED_DIR
    cfg = chunk_cfg or default_chunking_config()

    tokenizer = kb_tokenizer_service.load_offline_tokenizer(tokenizer_dir)
    kb_chunking_service.validate_chunking_config(cfg, tokenizer.metadata.model_max_length)

    corpus_version, eligible_docs, excluded_ids, supp_warns = _admit_eligible_documents(
        sources_path, base_dir, manifest_path
    )
    proc_id = compute_processing_id(eligible_docs, tokenizer.metadata, cfg)

    active_dir = os.path.join(proc_dir, "active")
    active_manifest_path = os.path.join(active_dir, "processing_manifest.json")
    active_report_path = os.path.join(active_dir, "quality_report.json")
    if not rebuild and os.path.isfile(active_manifest_path) and os.path.isfile(active_report_path):
        try:
            existing_val = validate_processed_corpus_offline(
                sources_path=sources_path,
                kb_base_dir=base_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tokenizer_dir,
                chunk_cfg=cfg,
            )
            if existing_val.processing_id == proc_id and existing_val.ready_for_indexing:
                return existing_val
        except Exception:
            pass

    lock_path = _acquire_writer_lock(proc_dir)
    staging_dir = tempfile.mkdtemp(prefix="staging_", dir=proc_dir)
    try:
        all_segments: List[NormalizedSourceSegment] = []
        all_chunks: List[ProcessedChunkRecord] = []
        doc_reports: List[DocumentQualityReport] = []
        blockers: List[str] = []

        for doc in eligible_docs:
            segs, page_sums, expected_cnt, doc_warns = kb_extraction_service.extract_document_segments(
                doc, base_dir, tokenizer
            )
            chunks = kb_chunking_service.chunk_document_segments(
                doc, segs, tokenizer, cfg, corpus_version, proc_id
            )
            all_segments.extend(segs)
            all_chunks.extend(chunks)

            idx_segs = [s for s in segs if s.is_indexable]
            excl_segs = [s for s in segs if not s.is_indexable]
            cov = kb_chunking_service.compute_substantive_coverage(segs, chunks)
            tok_list = [c.token_count for c in chunks]
            oversized = sum(1 for t in tok_list if t > cfg.hard_max_tokens)
            unrel_eq = sum(
                1
                for s in segs
                if s.content_kind == ContentKind.EQUATION
                and s.quality_state == ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED
            )
            unrel_tbl = sum(
                1
                for s in segs
                if s.content_kind == ContentKind.TABLE
                and s.quality_state != ExtractionQualityState.RELIABLE
            )
            empty_pages = tuple(p.page_number for p in page_sums if p.status == "empty_or_image_only")

            if not idx_segs or cov < 1.0 - 1e-6:
                msg = f"{doc.doc_id}: insufficient extraction or coverage ({cov:.3f})"
                if doc.source_authority in (SourceAuthority.PRIMARY, SourceAuthority.INTERNAL):
                    blockers.append(msg)
                else:
                    supp_warns.append(msg)

            doc_reports.append(
                DocumentQualityReport(
                    doc_id=doc.doc_id,
                    source_authority=doc.source_authority,
                    format=doc.format,
                    expected_pages_or_artifacts=expected_cnt,
                    extracted_pages_or_artifacts=expected_cnt - len(empty_pages),
                    empty_or_image_only_pages=empty_pages,
                    failed_pages_or_artifacts=(),
                    extracted_char_count=sum(s.char_count for s in idx_segs),
                    extracted_token_count=sum(s.token_count for s in idx_segs),
                    indexable_segments_count=len(idx_segs),
                    excluded_segments_count=len(excl_segs),
                    exclusion_reasons=tuple(dict.fromkeys(s.exclusion_reason for s in excl_segs if s.exclusion_reason)),
                    substantive_source_coverage=cov,
                    chunk_count=len(chunks),
                    min_chunk_tokens=min(tok_list) if tok_list else 0,
                    median_chunk_tokens=float(statistics.median(tok_list)) if tok_list else 0.0,
                    mean_chunk_tokens=float(statistics.mean(tok_list)) if tok_list else 0.0,
                    max_chunk_tokens=max(tok_list) if tok_list else 0,
                    oversized_chunks_count=oversized,
                    warnings=tuple(dict.fromkeys(list(doc_warns) + [w for s in segs for w in s.quality_warnings])),
                    unreliable_equation_count=unrel_eq,
                    unreliable_table_count=unrel_tbl,
                    page_summaries=tuple(page_sums),
                    preview_chunk_ids=tuple(c.chunk_id for c in chunks[:3]),
                )
            )

        by_hash: Dict[str, List[ProcessedChunkRecord]] = defaultdict(list)
        seen_chunk_ids: set[str] = set()
        dup_id_cnt = 0
        for ch in all_chunks:
            if ch.chunk_id in seen_chunk_ids:
                dup_id_cnt += 1
            seen_chunk_ids.add(ch.chunk_id)
            by_hash[ch.chunk_content_hash].append(ch)

        dup_groups: List[DuplicatePassageGroup] = []
        dup_map: Dict[str, str] = {}
        for h_val, grp in by_hash.items():
            if len(grp) > 1:
                doc_set = {g.doc_id for g in grp}
                if len(doc_set) > 1 or any(abs(grp[i].chunk_sequence - grp[i + 1].chunk_sequence) > 1 for i in range(len(grp) - 1)):
                    first_id = grp[0].chunk_id
                    for g in grp[1:]:
                        dup_map[g.chunk_id] = first_id
                    dup_groups.append(
                        DuplicatePassageGroup(
                            content_hash=h_val,
                            chunk_ids=tuple(g.chunk_id for g in grp),
                            doc_ids=tuple(sorted(doc_set)),
                        )
                    )

        final_chunks = [
            ch.model_copy(update={"exact_duplicate_of": dup_map[ch.chunk_id]}) if ch.chunk_id in dup_map else ch
            for ch in all_chunks
        ]

        seg_by_id = {s.segment_id: s for s in all_segments}
        prov_errors = 0
        for ch in final_chunks:
            if kb_chunking_service.verify_chunk_provenance(ch, seg_by_id, tokenizer, cfg.hard_max_tokens):
                prov_errors += 1

        oversized_total = sum(1 for ch in final_chunks if ch.token_count > cfg.hard_max_tokens)
        if dup_id_cnt > 0:
            blockers.append(f"DUPLICATE_CHUNK_IDS:{dup_id_cnt}")
        if prov_errors > 0:
            blockers.append(f"INVALID_CHUNK_PROVENANCE:{prov_errors}")
        if oversized_total > 0:
            blockers.append(f"OVERSIZED_CHUNKS:{oversized_total}")

        segs_path = os.path.join(staging_dir, "segments.jsonl")
        chunks_path = os.path.join(staging_dir, "chunks.jsonl")
        report_path = os.path.join(staging_dir, "quality_report.json")
        p_manifest_path = os.path.join(staging_dir, "processing_manifest.json")

        with open(segs_path, "w", encoding="utf-8") as sf:
            for s in all_segments:
                sf.write(s.model_dump_json() + "\n")
        with open(chunks_path, "w", encoding="utf-8") as cf:
            for ch in final_chunks:
                cf.write(ch.model_dump_json() + "\n")

        out_bytes = os.path.getsize(segs_path) + os.path.getsize(chunks_path)
        report = ProcessingQualityReport(
            processing_id=proc_id,
            corpus_version=corpus_version,
            ready_for_indexing=len(blockers) == 0,
            blockers=tuple(blockers),
            supplementary_warnings=tuple(supp_warns),
            total_documents_processed=len(eligible_docs),
            total_segments=len(all_segments),
            total_chunks=len(final_chunks),
            duplicate_chunk_ids_count=dup_id_cnt,
            missing_or_invalid_provenance_count=prov_errors,
            oversized_chunks_count=oversized_total,
            exact_duplicate_groups=tuple(dup_groups),
            processing_time_seconds=time.perf_counter() - t0,
            output_total_bytes=out_bytes,
            document_reports=tuple(doc_reports),
        )
        with open(report_path, "w", encoding="utf-8") as rf:
            rf.write(report.model_dump_json(indent=2) + "\n")

        p_manifest = ProcessedCorpusManifest(
            schema_version=PROCESSING_SCHEMA_VERSION,
            processing_id=proc_id,
            corpus_version=corpus_version,
            generated_at_utc=datetime.now(timezone.utc),
            extraction_version=kb_extraction_service.EXTRACTION_VERSION,
            normalization_version=kb_extraction_service.NORMALIZATION_VERSION,
            chunking_version=kb_chunking_service.CHUNKING_VERSION,
            tokenizer=tokenizer.metadata,
            chunking_config=cfg,
            eligible_doc_ids=tuple(d.doc_id for d in eligible_docs),
            excluded_doc_ids=tuple(excluded_ids),
            eligible_doc_hashes=tuple((d.doc_id, d.sha256 or "") for d in eligible_docs),
            segments_rel_path="segments.jsonl",
            segments_sha256=_sha256_file(segs_path),
            chunks_rel_path="chunks.jsonl",
            chunks_sha256=_sha256_file(chunks_path),
            report_rel_path="quality_report.json",
            report_sha256=_sha256_file(report_path),
            total_segments=len(all_segments),
            total_chunks=len(final_chunks),
        )
        with open(p_manifest_path, "w", encoding="utf-8") as mf:
            mf.write(p_manifest.model_dump_json(indent=2) + "\n")

        backup_dir = os.path.join(proc_dir, ".prev_active")
        if os.path.exists(backup_dir):
            shutil.rmtree(backup_dir, ignore_errors=True)
        try:
            if os.path.exists(active_dir):
                os.replace(active_dir, backup_dir)
            os.replace(staging_dir, active_dir)
            if os.path.exists(backup_dir):
                shutil.rmtree(backup_dir, ignore_errors=True)
        except Exception:
            if not os.path.exists(active_dir) and os.path.exists(backup_dir):
                os.replace(backup_dir, active_dir)
            raise

        return report
    finally:
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
        _release_writer_lock(lock_path)


def validate_processed_corpus_offline(
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    processed_dir: Optional[str] = None,
    tokenizer_dir: Optional[str] = None,
    chunk_cfg: Optional[ChunkingConfig] = None,
) -> ProcessingQualityReport:
    base_dir = kb_base_dir or config.KB_BASE_DIR
    proc_dir = processed_dir or config.KB_PROCESSED_DIR
    active_dir = os.path.join(proc_dir, "active")
    cfg = chunk_cfg or default_chunking_config()

    p_manifest_path = os.path.join(active_dir, "processing_manifest.json")
    if not os.path.isfile(p_manifest_path):
        raise ProcessingError("Processed corpus manifest not found. Run 'python -m app.kb_cli process' first.")

    with open(p_manifest_path, "r", encoding="utf-8") as f:
        p_manifest = ProcessedCorpusManifest.model_validate(json.load(f))

    if p_manifest.schema_version != PROCESSING_SCHEMA_VERSION:
        raise ProcessingError(f"Unsupported processed schema version: {p_manifest.schema_version!r}")

    tokenizer = kb_tokenizer_service.load_offline_tokenizer(tokenizer_dir)
    corpus_version, eligible_docs, _, _ = _admit_eligible_documents(sources_path, base_dir, manifest_path)
    expected_proc_id = compute_processing_id(eligible_docs, tokenizer.metadata, cfg)

    if p_manifest.processing_id != expected_proc_id or p_manifest.corpus_version != corpus_version:
        raise ProcessingError(
            f"Stale processed corpus (stored={p_manifest.processing_id}, expected={expected_proc_id}). Rebuild required."
        )

    for rel, expected_sha in (
        (p_manifest.segments_rel_path, p_manifest.segments_sha256),
        (p_manifest.chunks_rel_path, p_manifest.chunks_sha256),
        (p_manifest.report_rel_path, p_manifest.report_sha256),
    ):
        fpath = os.path.join(active_dir, rel)
        if not os.path.isfile(fpath):
            raise ProcessingError(f"Missing processed artifact: {rel}")
        if _sha256_file(fpath) != expected_sha:
            raise ProcessingError(f"Corrupted processed artifact (SHA-256 mismatch): {rel}")

    segs_by_id: Dict[str, NormalizedSourceSegment] = {}
    with open(os.path.join(active_dir, p_manifest.segments_rel_path), "r", encoding="utf-8") as sf:
        for ln in sf:
            if ln.strip():
                seg = NormalizedSourceSegment.model_validate_json(ln)
                segs_by_id[seg.segment_id] = seg

    seen_ids: set[str] = set()
    eligible_set = {d.doc_id for d in eligible_docs}
    with open(os.path.join(active_dir, p_manifest.chunks_rel_path), "r", encoding="utf-8") as cf:
        for ln in cf:
            if not ln.strip():
                continue
            ch = ProcessedChunkRecord.model_validate_json(ln)
            if ch.doc_id not in eligible_set:
                raise ProcessingError(f"Ineligible document chunk present: {ch.doc_id}")
            if ch.chunk_id in seen_ids:
                raise ProcessingError(f"Duplicate chunk_id in processed output: {ch.chunk_id}")
            seen_ids.add(ch.chunk_id)
            errs = kb_chunking_service.verify_chunk_provenance(ch, segs_by_id, tokenizer, cfg.hard_max_tokens)
            if errs:
                raise ProcessingError(f"Chunk provenance verification failed: {errs[0]}")

    with open(os.path.join(active_dir, p_manifest.report_rel_path), "r", encoding="utf-8") as rf:
        return ProcessingQualityReport.model_validate(json.load(rf))


def inspect_processed_chunks(
    processed_dir: Optional[str] = None,
    doc_id: Optional[str] = None,
    chunk_id: Optional[str] = None,
    quality_state: Optional[ExtractionQualityState] = None,
    query: Optional[str] = None,
    eligible_only: bool = False,
    limit: int = 5,
) -> List[ProcessedChunkRecord]:
    proc_dir = processed_dir or config.KB_PROCESSED_DIR
    chunks_path = os.path.join(proc_dir, "active", "chunks.jsonl")
    if not os.path.isfile(chunks_path):
        raise ProcessingError("No processed chunks found. Run 'python -m app.kb_cli process' first.")
    q_low = query.lower().strip() if query else None
    results: List[ProcessedChunkRecord] = []
    with open(chunks_path, "r", encoding="utf-8") as cf:
        for ln in cf:
            if not ln.strip():
                continue
            ch = ProcessedChunkRecord.model_validate_json(ln)
            if doc_id is not None and ch.doc_id != doc_id:
                continue
            if chunk_id is not None and ch.chunk_id != chunk_id:
                continue
            if quality_state is not None and ch.quality_state != quality_state:
                continue
            if eligible_only and not ch.indexing_eligible:
                continue
            if q_low is not None and q_low not in ch.source_text.lower() and q_low not in ch.contextual_prefix.lower():
                continue
            results.append(ch)
            if len(results) >= limit:
                break
    return results
