import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

from app.models.knowledge_base import DocumentMetadataRecord, PermissionStatus
from app.models.knowledge_base_processing import (
    ChunkingConfig,
    ContentKind,
    ExtractionQualityState,
    NormalizedSourceSegment,
    ProcessedChunkRecord,
    SourceSegmentRef,
)
from app.services.kb_extraction_service import EXTRACTION_VERSION
from app.services.kb_tokenizer_service import OfflineTokenizer

CHUNKING_VERSION = "1.1.0"

_QUALITY_RANK = {
    ExtractionQualityState.RELIABLE: 0,
    ExtractionQualityState.WARNINGS: 1,
    ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED: 2,
}


def validate_chunking_config(cfg: ChunkingConfig, model_max_length: int) -> None:
    if cfg.min_tokens <= 0:
        raise ValueError("min_tokens must be positive.")
    if cfg.min_tokens > cfg.preferred_tokens:
        raise ValueError("min_tokens cannot exceed preferred_tokens.")
    if cfg.preferred_tokens > cfg.hard_max_tokens:
        raise ValueError("preferred_tokens cannot exceed hard_max_tokens.")
    if cfg.hard_max_tokens > model_max_length:
        raise ValueError(
            f"hard_max_tokens ({cfg.hard_max_tokens}) exceeds model_max_length ({model_max_length})."
        )
    if cfg.overlap_tokens < 0 or cfg.overlap_tokens >= cfg.preferred_tokens:
        raise ValueError("overlap_tokens must be >= 0 and < preferred_tokens.")


def build_contextual_prefix(
    doc: DocumentMetadataRecord,
    heading_path: Tuple[str, ...],
    extra_context: Optional[str] = None,
) -> str:
    clean_headings = list(heading_path)
    title_low = doc.title.lower().strip()
    while clean_headings and clean_headings[0].lower().strip() == title_low:
        clean_headings.pop(0)
    parts = [doc.title]
    if clean_headings:
        parts.append(" > ".join(clean_headings))
    if extra_context:
        parts.append(extra_context)
    return " | ".join(parts)


def assemble_embedding_input(contextual_prefix: str, source_text: str) -> str:
    if not contextual_prefix:
        return source_text
    return f"{contextual_prefix}\n\n{source_text}"


def _bounded_prefix(
    doc: DocumentMetadataRecord,
    heading_path: Tuple[str, ...],
    tokenizer: OfflineTokenizer,
    hard_max_tokens: int,
    extra_context: Optional[str] = None,
) -> str:
    prefix = build_contextual_prefix(doc, heading_path, extra_context)
    max_prefix_tokens = max(16, hard_max_tokens // 3)
    if tokenizer.count_tokens(prefix, add_special_tokens=True) <= max_prefix_tokens:
        return prefix
    trimmed = build_contextual_prefix(doc, heading_path[-1:] if heading_path else (), extra_context)
    if tokenizer.count_tokens(trimmed, add_special_tokens=True) <= max_prefix_tokens:
        return trimmed
    return doc.title[:160]


def _split_oversized_segment(
    seg: NormalizedSourceSegment,
    doc: DocumentMetadataRecord,
    tokenizer: OfflineTokenizer,
    cfg: ChunkingConfig,
) -> List[Tuple[str, SourceSegmentRef, Optional[str]]]:
    text = seg.normalized_text
    if not text:
        return []

    extra_table_hdr: Optional[str] = None
    if seg.content_kind == ContentKind.TABLE:
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].lstrip().startswith("|"):
            extra_table_hdr = lines[0][:120]

    base_prefix = _bounded_prefix(doc, seg.heading_path, tokenizer, cfg.hard_max_tokens)
    _, offsets = tokenizer.encode_offsets(text, add_special_tokens=False)
    if not offsets:
        return []

    pieces: List[Tuple[str, SourceSegmentRef, Optional[str]]] = []
    idx = 0
    n_tok = len(offsets)
    while idx < n_tok:
        prefix = (
            _bounded_prefix(doc, seg.heading_path, tokenizer, cfg.hard_max_tokens, extra_table_hdr)
            if (idx > 0 and extra_table_hdr)
            else base_prefix
        )
        prefix_toks = tokenizer.count_tokens(assemble_embedding_input(prefix, ""), add_special_tokens=True)
        budget = max(8, min(cfg.preferred_tokens, cfg.hard_max_tokens - prefix_toks))
        end_idx = min(n_tok, idx + budget)
        while end_idx > idx + 1:
            c_start = 0 if idx == 0 else offsets[idx][0]
            c_end = len(text) if end_idx >= n_tok else offsets[end_idx - 1][1]
            sub = text[c_start:c_end]
            total_tok = tokenizer.count_tokens(assemble_embedding_input(prefix, sub), add_special_tokens=True)
            if total_tok <= cfg.hard_max_tokens:
                break
            step_back = max(1, (total_tok - cfg.hard_max_tokens))
            end_idx = max(idx + 1, end_idx - step_back)

        c_start = 0 if idx == 0 else offsets[idx][0]
        c_end = len(text) if end_idx >= n_tok else offsets[end_idx - 1][1]
        sub = text[c_start:c_end]
        if sub:
            pieces.append(
                (
                    sub,
                    SourceSegmentRef(
                        segment_id=seg.segment_id,
                        page_number=seg.page_number,
                        page_label=seg.page_label,
                        char_start=c_start,
                        char_end=c_end,
                        segment_sha256=seg.segment_sha256,
                    ),
                    extra_table_hdr if (idx > 0 and extra_table_hdr) else None,
                )
            )
        if end_idx >= n_tok:
            break
        advance = max(1, (end_idx - idx) - cfg.overlap_tokens)
        idx += advance

    return pieces


def _make_chunk_record(
    doc: DocumentMetadataRecord,
    pieces: Sequence[Tuple[NormalizedSourceSegment, str, SourceSegmentRef]],
    contextual_prefix: str,
    chunk_seq: int,
    corpus_version: str,
    processing_id: str,
    cfg: ChunkingConfig,
    tokenizer: OfflineTokenizer,
) -> ProcessedChunkRecord:
    source_text = "\n\n".join(p[1] for p in pieces)
    full_input = assemble_embedding_input(contextual_prefix, source_text)
    token_count = tokenizer.count_tokens(full_input, add_special_tokens=True)
    source_token_count = tokenizer.count_tokens(source_text, add_special_tokens=False)
    content_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()

    first_seg = pieces[0][0]
    pages = sorted({p[0].page_number for p in pieces if p[0].page_number is not None})
    labels = tuple(dict.fromkeys(p[0].page_label for p in pieces if p[0].page_label))
    seg_ids = tuple(dict.fromkeys(p[0].segment_id for p in pieces))
    kinds = tuple(dict.fromkeys(p[0].content_kind for p in pieces))
    refs = tuple(p[2] for p in pieces)
    warns = tuple(dict.fromkeys(w for p in pieces for w in p[0].quality_warnings))
    q_state = max((p[0].quality_state for p in pieces), key=lambda q: _QUALITY_RANK[q])

    id_payload = (
        f"{doc.doc_id}|{doc.version_identity}|{first_seg.artifact_sha256}|"
        f"{chunk_seq}|{content_hash}|{CHUNKING_VERSION}|{tokenizer.metadata.model_id}|"
        f"{tokenizer.metadata.revision}|{cfg.preferred_tokens}|{cfg.hard_max_tokens}|{cfg.overlap_tokens}"
    )
    chunk_id = hashlib.sha256(id_payload.encode("utf-8")).hexdigest()[:20]

    return ProcessedChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc.doc_id,
        doc_version=doc.version_identity,
        title=doc.title,
        publisher=doc.publisher,
        publication_identity=doc.version_identity,
        source_authority=doc.source_authority,
        document_type=doc.document_type,
        official_url=doc.source_url,
        resolved_artifact_url=first_seg.artifact_url or doc.resolved_url or doc.source_url,
        doc_sha256=doc.sha256 or first_seg.artifact_sha256,
        artifact_sha256=first_seg.artifact_sha256,
        page_start=pages[0] if pages else None,
        page_end=pages[-1] if pages else None,
        contributing_pages=tuple(pages),
        contributing_segment_ids=seg_ids,
        printed_page_labels=labels,
        heading_path=first_seg.heading_path,
        section_id=first_seg.section_id,
        section_anchor=first_seg.section_anchor,
        content_kinds=kinds,
        source_text=source_text,
        contextual_prefix=contextual_prefix,
        segment_refs=refs,
        chunk_sequence=chunk_seq,
        token_count=token_count,
        source_token_count=source_token_count,
        chunk_content_hash=content_hash,
        corpus_version=corpus_version,
        processing_id=processing_id,
        extraction_version=EXTRACTION_VERSION,
        chunking_version=CHUNKING_VERSION,
        tokenizer_id=tokenizer.metadata.model_id,
        tokenizer_revision=tokenizer.metadata.revision,
        tokenizer_asset_sha256=tokenizer.metadata.tokenizer_asset_sha256,
        quality_state=q_state,
        quality_warnings=warns,
        indexing_eligible=(
            q_state != ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED
            and doc.usage_permissions.automated_indexing == PermissionStatus.ALLOWED
        ),
        usage_permissions=doc.usage_permissions,
    )


def chunk_document_segments(
    doc: DocumentMetadataRecord,
    segments: Sequence[NormalizedSourceSegment],
    tokenizer: OfflineTokenizer,
    cfg: ChunkingConfig,
    corpus_version: str,
    processing_id: str,
) -> List[ProcessedChunkRecord]:
    validate_chunking_config(cfg, tokenizer.metadata.model_max_length)
    indexable = [s for s in segments if s.is_indexable and s.normalized_text]
    if not indexable:
        return []

    chunks: List[ProcessedChunkRecord] = []
    cur_pieces: List[Tuple[NormalizedSourceSegment, str, SourceSegmentRef]] = []
    cur_section_key: Optional[Tuple[str, Tuple[str, ...]]] = None

    def _flush() -> None:
        nonlocal cur_pieces
        if not cur_pieces:
            return
        prefix = _bounded_prefix(doc, cur_pieces[0][0].heading_path, tokenizer, cfg.hard_max_tokens)
        chunks.append(
            _make_chunk_record(
                doc,
                cur_pieces,
                prefix,
                len(chunks),
                corpus_version,
                processing_id,
                cfg,
                tokenizer,
            )
        )
        cur_pieces = []

    for seg in indexable:
        sec_key = (seg.artifact_path, seg.heading_path)
        if cur_section_key is not None and sec_key != cur_section_key:
            _flush()
        cur_section_key = sec_key

        prefix = _bounded_prefix(doc, seg.heading_path, tokenizer, cfg.hard_max_tokens)
        single_ref = SourceSegmentRef(
            segment_id=seg.segment_id,
            page_number=seg.page_number,
            page_label=seg.page_label,
            char_start=0,
            char_end=len(seg.normalized_text),
            segment_sha256=seg.segment_sha256,
        )
        single_full_toks = tokenizer.count_tokens(
            assemble_embedding_input(prefix, seg.normalized_text),
            add_special_tokens=True,
        )

        if single_full_toks > cfg.hard_max_tokens:
            _flush()
            split_items = _split_oversized_segment(seg, doc, tokenizer, cfg)
            for sub_text, sub_ref, extra_ctx in split_items:
                sub_prefix = _bounded_prefix(
                    doc, seg.heading_path, tokenizer, cfg.hard_max_tokens, extra_ctx
                )
                chunks.append(
                    _make_chunk_record(
                        doc,
                        [(seg, sub_text, sub_ref)],
                        sub_prefix,
                        len(chunks),
                        corpus_version,
                        processing_id,
                        cfg,
                        tokenizer,
                    )
                )
            continue

        if cur_pieces:
            candidate_text = "\n\n".join([p[1] for p in cur_pieces] + [seg.normalized_text])
            cand_toks = tokenizer.count_tokens(
                assemble_embedding_input(prefix, candidate_text),
                add_special_tokens=True,
            )
            if cand_toks > cfg.preferred_tokens and (
                cand_toks > cfg.hard_max_tokens
                or tokenizer.count_tokens(
                    assemble_embedding_input(prefix, "\n\n".join(p[1] for p in cur_pieces)),
                    add_special_tokens=True,
                )
                >= cfg.min_tokens
            ):
                overlap_tail: List[Tuple[NormalizedSourceSegment, str, SourceSegmentRef]] = []
                if cfg.overlap_tokens > 0:
                    acc = 0
                    for p in reversed(cur_pieces):
                        p_toks = tokenizer.count_tokens(p[1], add_special_tokens=False)
                        if acc + p_toks <= cfg.overlap_tokens:
                            overlap_tail.insert(0, p)
                            acc += p_toks
                        else:
                            break
                _flush()
                if overlap_tail:
                    ov_text = "\n\n".join([p[1] for p in overlap_tail] + [seg.normalized_text])
                    if (
                        tokenizer.count_tokens(assemble_embedding_input(prefix, ov_text), add_special_tokens=True)
                        <= cfg.hard_max_tokens
                    ):
                        cur_pieces.extend(overlap_tail)

        cur_pieces.append((seg, seg.normalized_text, single_ref))

    _flush()
    return chunks


def compute_substantive_coverage(
    segments: Sequence[NormalizedSourceSegment],
    chunks: Sequence[ProcessedChunkRecord],
) -> float:
    indexable = {s.segment_id: s for s in segments if s.is_indexable and s.char_count > 0}
    if not indexable:
        return 1.0
    ranges_by_seg: Dict[str, List[Tuple[int, int]]] = {sid: [] for sid in indexable}
    for ch in chunks:
        for ref in ch.segment_refs:
            if ref.segment_id in ranges_by_seg:
                ranges_by_seg[ref.segment_id].append((ref.char_start, ref.char_end))

    total_chars = 0
    covered_chars = 0
    for sid, seg in indexable.items():
        total_chars += len(seg.normalized_text)
        ivs = sorted(ranges_by_seg.get(sid, []))
        if not ivs:
            continue
        m_start, m_end = ivs[0]
        for s_pos, e_pos in ivs[1:]:
            if s_pos <= m_end:
                m_end = max(m_end, e_pos)
            else:
                covered_chars += max(0, m_end - m_start)
                m_start, m_end = s_pos, e_pos
        covered_chars += max(0, m_end - m_start)

    if total_chars == 0:
        return 1.0
    return min(1.0, covered_chars / total_chars)


def verify_chunk_provenance(
    chunk: ProcessedChunkRecord,
    seg_by_id: Dict[str, NormalizedSourceSegment],
    tokenizer: OfflineTokenizer,
    hard_max_tokens: int,
) -> List[str]:
    errors: List[str] = []
    full_input = assemble_embedding_input(chunk.contextual_prefix, chunk.source_text)
    actual_toks = tokenizer.count_tokens(full_input, add_special_tokens=True)
    if actual_toks > hard_max_tokens:
        errors.append(f"CHUNK_EXCEEDS_HARD_MAX:{chunk.chunk_id}:{actual_toks}>{hard_max_tokens}")
    if actual_toks != chunk.token_count:
        errors.append(f"CHUNK_TOKEN_COUNT_MISMATCH:{chunk.chunk_id}")
    actual_hash = hashlib.sha256(chunk.source_text.encode("utf-8")).hexdigest()
    if actual_hash != chunk.chunk_content_hash:
        errors.append(f"CHUNK_CONTENT_HASH_MISMATCH:{chunk.chunk_id}")
    expected_eligible = (
        chunk.quality_state != ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED
        and chunk.usage_permissions.automated_indexing == PermissionStatus.ALLOWED
    )
    if chunk.indexing_eligible != expected_eligible:
        errors.append(f"CHUNK_INDEXING_ELIGIBILITY_MISMATCH:{chunk.chunk_id}")
    if not chunk.segment_refs:
        errors.append(f"CHUNK_MISSING_SEGMENT_REFS:{chunk.chunk_id}")
        return errors
    for ref in chunk.segment_refs:
        seg = seg_by_id.get(ref.segment_id)
        if seg is None:
            errors.append(f"CHUNK_UNKNOWN_SEGMENT_REF:{chunk.chunk_id}:{ref.segment_id}")
            continue
        if seg.doc_id != chunk.doc_id:
            errors.append(f"CHUNK_CROSS_DOC_SEGMENT_REF:{chunk.chunk_id}:{ref.segment_id}")
        if ref.char_start < 0 or ref.char_end > len(seg.normalized_text) or ref.char_start >= ref.char_end:
            errors.append(f"CHUNK_INVALID_OFFSET:{chunk.chunk_id}:{ref.segment_id}")
            continue
        snippet = seg.normalized_text[ref.char_start : ref.char_end]
        if snippet not in chunk.source_text:
            errors.append(f"CHUNK_TEXT_MISMATCH:{chunk.chunk_id}:{ref.segment_id}")
    return errors
