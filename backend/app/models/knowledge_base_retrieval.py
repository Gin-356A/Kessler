from datetime import datetime
from enum import Enum
from typing import Dict, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.models.knowledge_base import SourceAuthority, UsagePermissions
from app.models.knowledge_base_processing import ExtractionQualityState, SourceSegmentRef


class RetrievalMode(str, Enum):
    HYBRID_RERANKED = "hybrid_reranked"
    HYBRID_RRF = "hybrid_rrf"
    SEMANTIC_ONLY = "semantic_only"
    LEXICAL_ONLY = "lexical_only"


class EvidenceSufficiencyState(str, Enum):
    SUFFICIENT_EVIDENCE = "sufficient_evidence"
    LIMITED_EVIDENCE = "limited_evidence"
    NO_RELEVANT_EVIDENCE = "no_relevant_evidence"
    KNOWLEDGE_BASE_UNAVAILABLE = "knowledge_base_unavailable"


class QueryIntent(str, Enum):
    NASA_REQUIREMENT = "nasa_requirement"
    NASA_BEST_PRACTICE = "nasa_best_practice"
    KESSLER_IMPLEMENTATION = "kessler_implementation"
    SCIENTIFIC_METHODOLOGY = "scientific_methodology"
    MIXED = "mixed"
    GENERAL = "general"


class ProcessedQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    original_query: str
    normalized_query: str
    lexical_terms: Tuple[str, ...] = ()
    semantic_query: str
    expanded_terms: Tuple[str, ...] = ()
    concept_tags: Tuple[str, ...] = ()
    negative_concepts: Tuple[str, ...] = ()
    intent: QueryIntent
    embedding_token_count: int = Field(..., ge=1)
    terminology_version: str


class ProvisionedRerankerManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0.0"
    model_id: str
    revision: str
    architecture: str
    max_seq_length: int = Field(..., ge=64)
    asset_hashes: Tuple[Tuple[str, str], ...] = ()
    tokenizer_asset_sha256: str
    dependency_versions: Tuple[Tuple[str, str], ...] = ()
    total_bytes: int = Field(..., ge=0)
    provisioning_status: str = "ready"
    provisioned_at_utc: datetime


class CitationRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    citation_id: str
    chunk_id: str
    doc_id: str
    doc_title: str
    doc_version: str
    source_authority: SourceAuthority
    document_type: str
    official_url: Optional[str] = None
    resolved_artifact_url: Optional[str] = None
    page_start: Optional[int] = Field(None, ge=1)
    page_end: Optional[int] = Field(None, ge=1)
    contributing_pages: Tuple[int, ...] = ()
    printed_page_labels: Tuple[str, ...] = ()
    heading_path: Tuple[str, ...] = ()
    section_id: Optional[str] = None
    section_anchor: Optional[str] = None
    supporting_text: str
    artifact_sha256: str
    segment_refs: Tuple[SourceSegmentRef, ...] = ()
    chunk_content_hash: str
    quality_state: ExtractionQualityState
    quality_warnings: Tuple[str, ...] = ()
    corpus_version: str
    processing_id: str
    index_id: str
    is_internal_implementation_evidence: bool = False
    usage_permissions: UsagePermissions


class RetrievedEvidenceItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    evidence_id: str
    rank: int = Field(..., ge=1)
    chunk_id: str
    semantic_rank: Optional[int] = Field(None, ge=1)
    semantic_distance: Optional[float] = None
    semantic_similarity: Optional[float] = None
    lexical_rank: Optional[int] = Field(None, ge=1)
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    reranker_raw_score: Optional[float] = None
    reranker_windows_scored: int = Field(0, ge=0)
    source_preference_adjustment: float = 0.0
    final_score: float
    citation: CitationRecord


class KnowledgeRetrievalRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(5, ge=1, le=10)
    doc_ids: Optional[Tuple[str, ...]] = None
    source_authorities: Optional[Tuple[SourceAuthority, ...]] = None
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANKED
    include_diagnostics: bool = False


class KnowledgeRetrievalResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    evidence_contract_version: str = "1.0.0"
    original_query: str
    normalized_query: str
    query_intent: QueryIntent
    actual_retrieval_mode: RetrievalMode
    sufficiency_state: EvidenceSufficiencyState
    degraded: bool = False
    warnings: Tuple[str, ...] = ()
    evidence_items: Tuple[RetrievedEvidenceItem, ...] = ()
    omitted_relevant_count: int = Field(0, ge=0)
    corpus_version: str
    processing_id: str
    index_id: str
    ranking_config_id: str
    embedding_model_id: str
    reranker_model_id: Optional[str] = None
    timings_ms: Dict[str, float] = Field(default_factory=dict)
    served_from_cache: bool = False


class KnowledgeStatusResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    state: str
    corpus_version: Optional[str] = None
    processing_id: Optional[str] = None
    index_id: Optional[str] = None
    embedding_model_provisioned: bool = False
    reranker_model_provisioned: bool = False
    models_loaded: bool = False
    eligible_chunks_count: Optional[int] = None
    warnings: Tuple[str, ...] = ()
