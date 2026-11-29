from datetime import datetime
from enum import Enum
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.models.knowledge_base import DocumentFormat, SourceAuthority, UsagePermissions


class ContentKind(str, Enum):
    PROSE = "prose"
    DEFINITION = "definition"
    REQUIREMENT = "requirement"
    PROCEDURE = "procedure"
    WARNING = "warning"
    EQUATION = "equation"
    TABLE = "table"
    CAPTION = "caption"
    HEADING = "heading"
    LIST_ITEM = "list_item"
    CODE_BLOCK = "code_block"


class ExtractionQualityState(str, Enum):
    RELIABLE = "reliable"
    WARNINGS = "warnings"
    MANUAL_INTERPRETATION_REQUIRED = "manual_interpretation_required"


class TokenizerMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_id: str
    revision: str
    model_max_length: int = Field(..., ge=64)
    special_tokens_overhead: int = Field(..., ge=0)
    tokenizer_asset_sha256: str


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    preferred_tokens: int = Field(300, ge=16)
    hard_max_tokens: int = Field(384, ge=32)
    overlap_tokens: int = Field(48, ge=0)
    min_tokens: int = Field(80, ge=1)


class NormalizedSourceSegment(BaseModel):
    model_config = ConfigDict(frozen=True)

    segment_id: str
    doc_id: str
    artifact_path: str
    artifact_sha256: str
    artifact_url: Optional[str] = None
    page_number: Optional[int] = Field(None, ge=1)
    page_label: Optional[str] = None
    heading_path: Tuple[str, ...] = ()
    section_id: Optional[str] = None
    section_anchor: Optional[str] = None
    content_kind: ContentKind
    raw_text: str
    normalized_text: str
    segment_sha256: str
    quality_state: ExtractionQualityState
    quality_warnings: Tuple[str, ...] = ()
    normalization_notes: Tuple[str, ...] = ()
    sequence_index: int = Field(..., ge=0)
    token_count: int = Field(..., ge=0)
    char_count: int = Field(..., ge=0)
    is_indexable: bool = True
    exclusion_reason: Optional[str] = None


class SourceSegmentRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    segment_id: str
    page_number: Optional[int] = Field(None, ge=1)
    page_label: Optional[str] = None
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)
    segment_sha256: str


class ProcessedChunkRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    doc_version: str
    title: str
    publisher: str
    publication_identity: str
    source_authority: SourceAuthority
    document_type: str
    official_url: Optional[str] = None
    resolved_artifact_url: Optional[str] = None
    doc_sha256: str
    artifact_sha256: str
    page_start: Optional[int] = Field(None, ge=1)
    page_end: Optional[int] = Field(None, ge=1)
    contributing_pages: Tuple[int, ...] = ()
    contributing_segment_ids: Tuple[str, ...] = ()
    printed_page_labels: Tuple[str, ...] = ()
    heading_path: Tuple[str, ...] = ()
    section_id: Optional[str] = None
    section_anchor: Optional[str] = None
    content_kinds: Tuple[ContentKind, ...] = ()
    source_text: str
    contextual_prefix: str
    segment_refs: Tuple[SourceSegmentRef, ...] = ()
    chunk_sequence: int = Field(..., ge=0)
    token_count: int = Field(..., ge=1)
    source_token_count: int = Field(..., ge=1)
    chunk_content_hash: str
    corpus_version: str
    processing_id: str
    extraction_version: str
    chunking_version: str
    tokenizer_id: str
    tokenizer_revision: str
    tokenizer_asset_sha256: str
    quality_state: ExtractionQualityState
    quality_warnings: Tuple[str, ...] = ()
    indexing_eligible: bool = True
    usage_permissions: UsagePermissions
    exact_duplicate_of: Optional[str] = None


class PageQualitySummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    page_number: int = Field(..., ge=1)
    page_label: Optional[str] = None
    char_count: int = Field(..., ge=0)
    segment_count: int = Field(..., ge=0)
    status: str
    warnings: Tuple[str, ...] = ()


class DocumentQualityReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    source_authority: SourceAuthority
    format: DocumentFormat
    expected_pages_or_artifacts: int = Field(..., ge=0)
    extracted_pages_or_artifacts: int = Field(..., ge=0)
    empty_or_image_only_pages: Tuple[int, ...] = ()
    failed_pages_or_artifacts: Tuple[str, ...] = ()
    extracted_char_count: int = Field(..., ge=0)
    extracted_token_count: int = Field(..., ge=0)
    indexable_segments_count: int = Field(..., ge=0)
    excluded_segments_count: int = Field(..., ge=0)
    exclusion_reasons: Tuple[str, ...] = ()
    substantive_source_coverage: float = Field(..., ge=0.0, le=1.0)
    chunk_count: int = Field(..., ge=0)
    min_chunk_tokens: int = Field(0, ge=0)
    median_chunk_tokens: float = Field(0.0, ge=0.0)
    mean_chunk_tokens: float = Field(0.0, ge=0.0)
    max_chunk_tokens: int = Field(0, ge=0)
    oversized_chunks_count: int = Field(0, ge=0)
    warnings: Tuple[str, ...] = ()
    unreliable_equation_count: int = Field(0, ge=0)
    unreliable_table_count: int = Field(0, ge=0)
    page_summaries: Tuple[PageQualitySummary, ...] = ()
    preview_chunk_ids: Tuple[str, ...] = ()


class DuplicatePassageGroup(BaseModel):
    model_config = ConfigDict(frozen=True)

    content_hash: str
    chunk_ids: Tuple[str, ...] = ()
    doc_ids: Tuple[str, ...] = ()
    handling_decision: str = "preserved_independent_provenance"


class ProcessedCorpusManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0.0"
    processing_id: str
    corpus_version: str
    generated_at_utc: datetime
    extraction_version: str
    normalization_version: str
    chunking_version: str
    tokenizer: TokenizerMetadata
    chunking_config: ChunkingConfig
    eligible_doc_ids: Tuple[str, ...] = ()
    excluded_doc_ids: Tuple[str, ...] = ()
    eligible_doc_hashes: Tuple[Tuple[str, str], ...] = ()
    segments_rel_path: str
    segments_sha256: str
    chunks_rel_path: str
    chunks_sha256: str
    report_rel_path: str
    report_sha256: str
    total_segments: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)


class ProcessingQualityReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    processing_id: str
    corpus_version: str
    ready_for_indexing: bool
    blockers: Tuple[str, ...] = ()
    supplementary_warnings: Tuple[str, ...] = ()
    total_documents_processed: int = Field(..., ge=0)
    total_segments: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)
    duplicate_chunk_ids_count: int = Field(0, ge=0)
    missing_or_invalid_provenance_count: int = Field(0, ge=0)
    oversized_chunks_count: int = Field(0, ge=0)
    exact_duplicate_groups: Tuple[DuplicatePassageGroup, ...] = ()
    processing_time_seconds: float = Field(..., ge=0.0)
    output_total_bytes: int = Field(..., ge=0)
    document_reports: Tuple[DocumentQualityReport, ...] = ()
