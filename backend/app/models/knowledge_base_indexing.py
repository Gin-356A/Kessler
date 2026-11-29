from datetime import datetime
from typing import Dict, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class ProvisionedModelManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0.0"
    model_id: str
    revision: str
    asset_hashes: Tuple[Tuple[str, str], ...] = ()
    model_config_sha256: str
    tokenizer_asset_sha256: str
    pooling_mode: str
    embedding_dimension: int = Field(..., ge=1)
    max_seq_length: int = Field(..., ge=1)
    dependency_versions: Tuple[Tuple[str, str], ...] = ()
    total_bytes: int = Field(..., ge=0)
    provisioning_status: str = "ready"
    provisioned_at_utc: datetime


class EmbeddingConfigSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_id: str
    revision: str
    pooling_mode: str
    embedding_dimension: int = Field(..., ge=1)
    dtype: str = "float32"
    normalize_embeddings: bool = True
    l2_norm_tolerance: float = Field(1e-5, gt=0.0)
    query_instruction: str
    similarity_metric: str = "cosine"
    batch_size: int = Field(32, ge=1)
    device: str = "cpu"


class IndexExclusionSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    reason: str
    count: int = Field(..., ge=0)


class IndexBuildStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    eligible_chunks: int = Field(..., ge=0)
    excluded_chunks: int = Field(..., ge=0)
    newly_generated_embeddings: int = Field(..., ge=0)
    reused_embeddings: int = Field(..., ge=0)
    indexed_records: int = Field(..., ge=0)
    failed_records: int = Field(..., ge=0)
    model_load_seconds: float = Field(0.0, ge=0.0)
    embedding_seconds: float = Field(0.0, ge=0.0)
    index_write_seconds: float = Field(0.0, ge=0.0)
    total_build_seconds: float = Field(0.0, ge=0.0)
    embeddings_per_second: float = Field(0.0, ge=0.0)
    model_size_bytes: int = Field(0, ge=0)
    index_size_bytes: int = Field(0, ge=0)
    peak_rss_mb: float = Field(0.0, ge=0.0)


class IndexManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0.0"
    index_algorithm_version: str = "1.0.0"
    index_id: str
    corpus_version: str
    processing_id: str
    eligible_chunks_sha256: str
    active_generation: str
    collection_name: str
    distance_metric: str = "cosine"
    model_manifest: ProvisionedModelManifest
    embedding_config: EmbeddingConfigSnapshot
    expected_count: int = Field(..., ge=0)
    actual_count: int = Field(..., ge=0)
    per_doc_counts: Dict[str, int] = Field(default_factory=dict)
    exclusion_summaries: Tuple[IndexExclusionSummary, ...] = ()
    build_stats: IndexBuildStats
    ready_for_retrieval: bool = False
    warnings: Tuple[str, ...] = ()
    generated_at_utc: datetime


class IndexValidationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    index_id: str
    valid: bool
    corpus_version: str
    processing_id: str
    active_generation: str
    expected_count: int = Field(..., ge=0)
    actual_count: int = Field(..., ge=0)
    missing_ids_count: int = Field(0, ge=0)
    unexpected_ids_count: int = Field(0, ge=0)
    metadata_mismatch_count: int = Field(0, ge=0)
    vector_error_count: int = Field(0, ge=0)
    blockers: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()
    cold_query_ms: Optional[float] = None
    warm_query_ms: Optional[float] = None


class DiagnosticSearchMatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    title: str
    source_authority: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    heading_path: Tuple[str, ...] = ()
    cosine_distance: float
    cosine_similarity: float
    source_text_preview: str
    quality_state: str
    indexing_eligible: bool


class DiagnosticSearchResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    index_id: str
    query: str
    query_token_count: int
    top_k: int
    matches: Tuple[DiagnosticSearchMatch, ...] = ()
    query_latency_ms: float = Field(..., ge=0.0)
