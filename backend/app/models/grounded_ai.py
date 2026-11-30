import math
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.knowledge_base import SourceAuthority, UsagePermissions
from app.models.knowledge_base_retrieval import CitationRecord, EvidenceSufficiencyState
from app.models.llm import AIErrorInfo, ClaimBasis, GenerationStatus, InferenceTimings, StructuredMode, TokenUsage


def _check_finite_opt(v: Optional[float]) -> Optional[float]:
    if v is not None and not math.isfinite(v):
        raise ValueError("Numeric value must be finite.")
    return v


class GroundedScenario(str, Enum):
    GENERAL_SCIENTIFIC_EXPLANATION = "general_scientific_explanation"
    SATELLITE_EXPLANATION = "satellite_explanation"
    CONJUNCTION_INTERPRETATION = "conjunction_interpretation"
    RISK_ASSESSMENT_INTERPRETATION = "risk_assessment_interpretation"
    MANEUVER_RESULT_INTERPRETATION = "maneuver_result_interpretation"
    OPTIMIZATION_SECONDARY_INTERPRETATION = "optimization_secondary_interpretation"


class PhysicsCompletenessState(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    EXPIRED = "expired"
    MISMATCHED = "mismatched"


class DataOriginKind(str, Enum):
    LIVE = "live"
    PERSISTED_OR_STALE = "persisted_or_stale"
    FIXED_DEMONSTRATION = "fixed_demonstration"
    HISTORICAL_PREDICTION = "historical_prediction"
    SYNTHETIC_FIXTURE = "synthetic_fixture"
    UNAVAILABLE = "unavailable"


class ValidationStatus(str, Enum):
    STRUCTURALLY_VALID = "structurally_valid"
    REFERENCE_VALIDATED = "reference_validated"
    DETERMINISTICALLY_VERIFIED = "deterministically_verified"
    INTERPRETATION_NOT_INDEPENDENTLY_VERIFIED = "interpretation_not_independently_verified"
    LIMITED_OR_UNSUPPORTED = "limited_or_unsupported"
    REJECTED = "rejected"


class GroundedContextSelection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: GroundedScenario
    norad_id: Optional[int] = Field(None, gt=0)
    conjunction_event_id: Optional[str] = Field(None, min_length=1, max_length=128)
    dataset_id: Optional[str] = Field(None, min_length=1, max_length=128)
    maneuver_result_id: Optional[str] = Field(None, min_length=1, max_length=128)
    include_rag_evidence: bool = True
    rag_query_override: Optional[str] = Field(None, min_length=1, max_length=512)
    allow_historical_snapshot: bool = False
    max_evidence_items: int = Field(4, ge=0, le=8)

    @model_validator(mode="after")
    def _validate_scenario_selectors(self) -> "GroundedContextSelection":
        if self.scenario == GroundedScenario.SATELLITE_EXPLANATION and self.norad_id is None:
            raise ValueError("norad_id is required for satellite_explanation.")
        if self.scenario in (
            GroundedScenario.CONJUNCTION_INTERPRETATION,
            GroundedScenario.RISK_ASSESSMENT_INTERPRETATION,
        ) and not self.conjunction_event_id:
            raise ValueError(f"conjunction_event_id is required for {self.scenario.value}.")
        if self.scenario in (
            GroundedScenario.MANEUVER_RESULT_INTERPRETATION,
            GroundedScenario.OPTIMIZATION_SECONDARY_INTERPRETATION,
        ) and not self.maneuver_result_id:
            raise ValueError(f"maneuver_result_id is required for {self.scenario.value}.")
        if self.scenario == GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION and (
            self.conjunction_event_id is not None or self.maneuver_result_id is not None
        ):
            raise ValueError("general_scientific_explanation cannot bind event or maneuver result IDs.")
        return self


class GroundedGenerationRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user_query: str = Field(..., min_length=1, max_length=16000)
    context_selection: GroundedContextSelection
    allow_compatibility_mode: Optional[bool] = None
    total_deadline_seconds: Optional[float] = Field(None, gt=0.0, le=600.0)

    @field_validator("total_deadline_seconds")
    @classmethod
    def _check_deadline(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite_opt(v)


class TrustedFact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_id: str
    category: str
    label: str
    value: str
    unit: Optional[str] = None
    numeric_value: Optional[float] = None
    timestamp_utc: Optional[datetime] = None
    norad_id: Optional[int] = None
    source_service: str

    @field_validator("numeric_value")
    @classmethod
    def _check_num(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite_opt(v)


class GroundedEvidenceRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_ref_id: str
    chunk_id: str
    doc_id: str
    doc_title: str
    source_authority: SourceAuthority
    page_start: Optional[int] = Field(None, ge=1)
    page_end: Optional[int] = Field(None, ge=1)
    heading_path: Tuple[str, ...] = ()
    official_url: Optional[str] = None
    supporting_text: str
    corpus_version: str
    processing_id: str
    index_id: str
    chunk_content_hash: str
    is_internal_implementation_evidence: bool = False
    usage_permissions: UsagePermissions


class ContextProvenance(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: Optional[str] = None
    dataset_metadata_digest: Optional[str] = None
    data_origin: DataOriginKind = DataOriginKind.UNAVAILABLE
    data_freshness: Optional[str] = None
    evaluation_reference_time_utc: Optional[datetime] = None
    conjunction_event_id: Optional[str] = None
    maneuver_result_id: Optional[str] = None
    evidence_lease_released: bool = True
    corpus_version: Optional[str] = None
    index_id: Optional[str] = None
    ranking_config_id: Optional[str] = None
    snapshot_valid_at_assembly: bool = True
    snapshot_revalidated_before_publish: bool = False


class ContextBudgetSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    retrieved_evidence_count: int = Field(0, ge=0)
    selected_evidence_count: int = Field(0, ge=0)
    omitted_evidence_count: int = Field(0, ge=0)
    context_selection_reason: str = "not_applicable"
    estimated_prompt_tokens: int = Field(0, ge=0)
    reserved_output_tokens: int = Field(0, ge=0)
    effective_context_budget_tokens: int = Field(0, ge=0)
    counting_method: str = "not_computed"
    is_approximate: bool = True
    actual_prompt_tokens: Optional[int] = Field(None, ge=0)
    actual_completion_tokens: Optional[int] = Field(None, ge=0)
    actual_total_tokens: Optional[int] = Field(None, ge=0)


class GroundedModelPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Direct answer to the user question.",
    )
    explanation: str = Field(
        ...,
        min_length=1,
        max_length=12000,
        description="Concise supporting explanation from supplied facts and evidence.",
    )
    referenced_fact_ids: Tuple[str, ...] = Field(
        default=(),
        description="Fact IDs (e.g. F1) used.",
    )
    referenced_evidence_ids: Tuple[str, ...] = Field(
        default=(),
        description="Evidence IDs (e.g. E1) used.",
    )
    supported_interpretation: Tuple[str, ...] = Field(
        default=(),
        description="Substantive interpretation points only (never reference IDs like E1 or F1).",
    )
    uncertainty_and_limitations: Tuple[str, ...] = Field(
        default=(),
        description="Scope conditions and scientific limitations.",
    )
    missing_information: Tuple[str, ...] = Field(
        default=(),
        description="Missing inputs or evidence, if any.",
    )


class GroundedFallbackPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    available: bool = False
    notice: str = ""
    trusted_facts: Tuple[TrustedFact, ...] = ()
    evidence_passages: Tuple[GroundedEvidenceRecord, ...] = ()
    limitations: Tuple[str, ...] = ()


class GroundedValidationReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ValidationStatus
    schema_valid: bool = False
    references_valid: bool = False
    numeric_checks_passed: bool = False
    safety_checks_passed: bool = False
    substantive_answer_passed: bool = False
    is_abstention: bool = False
    invalid_fact_refs: Tuple[str, ...] = ()
    invalid_evidence_refs: Tuple[str, ...] = ()
    numeric_mismatch_details: Tuple[str, ...] = ()
    safety_violation_details: Tuple[str, ...] = ()
    substantive_failure_details: Tuple[str, ...] = ()


class GroundedAIResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0.0"
    prompt_version: str
    request_id: str
    scenario: GroundedScenario
    generated_at_utc: datetime
    execution_status: GenerationStatus
    structured_mode_used: StructuredMode = StructuredMode.NONE
    validation: GroundedValidationReport
    server_claim_basis: ClaimBasis
    physics_completeness: PhysicsCompletenessState
    retrieval_evidence_sufficiency: EvidenceSufficiencyState = EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE
    evidence_sufficiency: EvidenceSufficiencyState
    provenance: ContextProvenance
    trusted_facts: Tuple[TrustedFact, ...] = ()
    selected_evidence: Tuple[GroundedEvidenceRecord, ...] = ()
    resolved_citations: Tuple[CitationRecord, ...] = ()
    authoritative_summary: Dict[str, Any] = Field(default_factory=dict)
    model_interpretation: Optional[GroundedModelPayload] = None
    fallback: Optional[GroundedFallbackPayload] = None
    budget: ContextBudgetSummary
    usage: Optional[TokenUsage] = None
    timings: InferenceTimings
    stage_timings_ms: Dict[str, float] = Field(default_factory=dict)
    warnings: Tuple[str, ...] = ()
    limitations: Tuple[str, ...] = ()
    error: Optional[AIErrorInfo] = None
