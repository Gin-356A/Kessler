from datetime import datetime
from enum import Enum
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class SourceAuthority(str, Enum):
    PRIMARY = "primary"
    SUPPLEMENTARY = "supplementary"
    INTERNAL = "internal"


class DocumentFormat(str, Enum):
    PDF = "pdf"
    HTML = "html"
    MARKDOWN = "markdown"


class PermissionStatus(str, Enum):
    ALLOWED = "allowed"
    RESTRICTED = "restricted"
    UNRESOLVED = "unresolved"


class DocumentValidationStatus(str, Enum):
    VALIDATED_ACTIVE = "validated_active"
    UNAVAILABLE = "unavailable"
    SUPERSEDED = "superseded"
    AWAITING_PERMISSION = "awaiting_permission"
    FAILED_VALIDATION = "failed_validation"
    PENDING = "pending"


class UsagePermissions(BaseModel):
    model_config = ConfigDict(frozen=True)

    local_acquisition: PermissionStatus
    automated_indexing: PermissionStatus
    redistribution: PermissionStatus
    rights_note: Optional[str] = None


class ApprovedSourceDefinition(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    version_identity: str
    title: str
    authors: Tuple[str, ...] = ()
    publisher: str
    publication_date: Optional[str] = None
    revision: Optional[str] = None
    source_url: Optional[str] = None
    allowed_domains: Tuple[str, ...] = ()
    expected_format: DocumentFormat
    language: str = "en"
    topic_categories: Tuple[str, ...] = ()
    source_authority: SourceAuthority
    document_type: str
    usage_permissions: UsagePermissions
    is_internal: bool = False
    internal_relative_path: Optional[str] = None
    resolve_landing_page: bool = False
    landing_link_keywords: Tuple[str, ...] = ()
    multi_page_html: bool = False
    chapter_link_substrings: Tuple[str, ...] = ()
    identity_keywords: Tuple[str, ...] = ()
    min_text_chars: int = Field(200, ge=0)


class ChapterArtifactRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    chapter_url: str
    relative_path: str
    size_bytes: int = Field(..., ge=0)
    sha256: str
    title: Optional[str] = None


class DocumentMetadataRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    version_identity: str
    title: str
    authors: Tuple[str, ...] = ()
    publisher: str
    publication_date: Optional[str] = None
    revision: Optional[str] = None
    source_url: Optional[str] = None
    resolved_url: Optional[str] = None
    retrieved_at_utc: Optional[datetime] = None
    relative_path: Optional[str] = None
    chapter_artifacts: Tuple[ChapterArtifactRecord, ...] = ()
    format: DocumentFormat
    language: str = "en"
    size_bytes: Optional[int] = Field(None, ge=0)
    sha256: Optional[str] = None
    page_count: Optional[int] = Field(None, ge=0)
    topic_categories: Tuple[str, ...] = ()
    source_authority: SourceAuthority
    document_type: str
    usage_permissions: UsagePermissions
    is_internal: bool = False
    validation_status: DocumentValidationStatus
    indexing_eligible: bool = False
    failure_reasons: Tuple[str, ...] = ()


class CorpusManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0.0"
    corpus_version: str
    generated_at_utc: datetime
    documents: Tuple[DocumentMetadataRecord, ...] = ()


class CorpusReadinessReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    corpus_version: str
    primary_ready: bool
    total_sources: int
    validated_active_count: int
    indexing_eligible_count: int
    unavailable_count: int
    awaiting_permission_count: int
    failed_validation_count: int
    primary_blockers: Tuple[str, ...] = ()
    supplementary_warnings: Tuple[str, ...] = ()
    documents: Tuple[DocumentMetadataRecord, ...] = ()
