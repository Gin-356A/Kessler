import math
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.grounded_ai import (
    ContextBudgetSummary,
    ContextProvenance,
    GroundedEvidenceRecord,
    GroundedModelPayload,
    PhysicsCompletenessState,
    TrustedFact,
    ValidationStatus,
)
from app.models.knowledge_base_retrieval import CitationRecord, EvidenceSufficiencyState
from app.models.llm import AIErrorInfo, ClaimBasis, InferenceTimings, TokenUsage
from app.models.maneuver import ManeuverCapabilityStatus
from app.models.risk import DataConfidenceLevel, RiskLevel
from app.models.simulation import SimulationEvidenceSnapshot


def _check_finite(v: Optional[float]) -> Optional[float]:
    if v is not None and not math.isfinite(v):
        raise ValueError("Numeric value must be finite.")
    return v


class DecisionIntent(str, Enum):
    GENERAL_SCIENTIFIC = "general_scientific"
    SATELLITE_IDENTIFICATION = "satellite_identification"
    ORBITAL_TRAJECTORY = "orbital_trajectory"
    CONJUNCTION_ANALYSIS = "conjunction_analysis"
    RISK_CONFIDENCE = "risk_confidence"
    MANEUVER_ANALYSIS = "maneuver_analysis"
    MANEUVER_COMPARISON = "maneuver_comparison"
    SECONDARY_SCREENING = "secondary_screening"
    FOLLOW_UP_CONTEXT = "follow_up_context"
    CLARIFICATION_NEEDED = "clarification_needed"
    UNSUPPORTED_OR_INSUFFICIENT = "unsupported_or_insufficient"


class DecisionOutcomeStatus(str, Enum):
    SUCCEEDED_GROUNDED = "succeeded_grounded"
    SUCCEEDED_DETERMINISTIC = "succeeded_deterministic"
    PARTIAL_RESULTS = "partial_results"
    CLARIFICATION_REQUIRED = "clarification_required"
    UNSUPPORTED_REQUEST = "unsupported_request"
    DETERMINISTIC_FALLBACK = "deterministic_fallback"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
    REJECTED_GENERATION = "rejected_generation"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class ResolvedEntityKind(str, Enum):
    SATELLITE = "satellite"
    CONJUNCTION_EVENT = "conjunction_event"
    MANEUVER_RESULT = "maneuver_result"
    SECONDARY_SCREENING_RESULT = "secondary_screening_result"


class ResolvedEntitySummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ResolvedEntityKind
    identifier: str
    label: str
    norad_id: Optional[int] = None
    dataset_id: Optional[str] = None
    source_precedence: str = "session_context"


class ManeuverCandidateComparisonItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    result_id: str
    label: str
    delta_v_magnitude_m_s: Optional[float] = None
    delta_v_frame: Optional[str] = None
    burn_time_utc: Optional[datetime] = None
    predicted_improvement_km: Optional[float] = None
    final_status: Optional[str] = None
    capability_status: ManeuverCapabilityStatus = ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL
    screening_completeness: Optional[str] = None
    modeled_constraints_met: bool = False
    compatible_for_direct_comparison: bool = False
    incompatibility_reason: Optional[str] = None
    reason_codes: Tuple[str, ...] = ()

    @field_validator("delta_v_magnitude_m_s", "predicted_improvement_km")
    @classmethod
    def _finite_nums(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v)


class ManeuverComparisonSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    compatible: bool = False
    incompatibility_reasons: Tuple[str, ...] = ()
    baseline_conjunction_event_id: Optional[str] = None
    baseline_dataset_id: Optional[str] = None
    candidates: Tuple[ManeuverCandidateComparisonItem, ...] = ()
    preferred_result_id: Optional[str] = None
    comparison_note: str = ""


class ModeledConstraintOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    result_id: str
    final_status: str
    modeled_constraints_met: bool = False
    operationally_approved: bool = False
    candidate_suitability_confirmed: bool = False
    screening_completeness_satisfied: bool = False
    reconstruction_consistent: bool = False
    target_constraints_satisfied: bool = False
    unresolved_conditions: Tuple[str, ...] = ()
    reason_codes: Tuple[str, ...] = ()


class RiskDecisionSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    risk_score: Optional[float] = None
    risk_classification: Optional[RiskLevel] = None
    data_confidence_level: Optional[DataConfidenceLevel] = None
    recommended_action_code: Optional[str] = None
    recommended_priority: Optional[str] = None
    is_heuristic_risk_score: bool = True
    pc_available: bool = False
    pc_unavailability_reason: str = "State covariance matrices and object hard-body radii are not present in TLE/OMM catalog data."
    is_upcoming_conjunction: Optional[bool] = None

    @field_validator("risk_score")
    @classmethod
    def _finite_risk(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v)


class ClarificationOption(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    identifier: str
    label: str
    kind: ResolvedEntityKind


class ClarificationPrompt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reason_code: str
    message: str
    candidates: Tuple[ClarificationOption, ...] = ()
    missing_parameters: Tuple[str, ...] = ()


class ConversationTurnRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    turn_index: int = Field(..., ge=1)
    timestamp_utc: datetime
    user_query: str = Field(..., max_length=1000)
    intent: DecisionIntent
    outcome_status: DecisionOutcomeStatus
    assistant_summary: str = Field("", max_length=1000)
    referenced_norad_ids: Tuple[int, ...] = ()
    conjunction_event_id: Optional[str] = None
    maneuver_result_id: Optional[str] = None


class SessionContextState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    context_version: int = Field(1, ge=1)
    created_at_utc: datetime
    updated_at_utc: datetime
    expires_at_utc: datetime
    selected_norad_ids: Tuple[int, ...] = ()
    primary_norad_id: Optional[int] = None
    secondary_norad_id: Optional[int] = None
    selected_conjunction_event_id: Optional[str] = None
    dataset_id: Optional[str] = None
    dataset_metadata_digest: Optional[str] = None
    evaluation_reference_time_utc: Optional[datetime] = None
    selected_maneuver_result_ids: Tuple[str, ...] = ()
    primary_maneuver_result_id: Optional[str] = None
    recent_evidence_chunk_ids: Tuple[str, ...] = ()
    recent_rag_query: Optional[str] = None
    pending_clarification: Optional[ClarificationPrompt] = None
    turns: Tuple[ConversationTurnRecord, ...] = ()


class ExplicitCalculationRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: str = Field(..., pattern="^(screen_conjunctions|assess_maneuver|orbit_trajectory)$")
    norad_id: Optional[int] = Field(None, gt=0)
    secondary_norad_id: Optional[int] = Field(None, gt=0)
    conjunction_event_id: Optional[str] = Field(None, min_length=1, max_length=128)
    horizon_hours: Optional[float] = Field(None, gt=0.0, le=168.0)
    threshold_km: Optional[float] = Field(None, gt=0.0, le=500.0)
    burn_window_minutes: Optional[float] = Field(None, gt=0.0, le=1440.0)

    @field_validator("horizon_hours", "threshold_km", "burn_window_minutes")
    @classmethod
    def _finite_calc(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v)


class DecisionSupportRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user_query: str = Field(..., min_length=1, max_length=16000)
    session_id: Optional[str] = Field(None, min_length=16, max_length=128)
    expected_context_version: Optional[int] = Field(None, ge=1)
    explicit_norad_ids: Tuple[int, ...] = ()
    explicit_conjunction_event_id: Optional[str] = Field(None, min_length=1, max_length=128)
    explicit_dataset_id: Optional[str] = Field(None, min_length=1, max_length=128)
    explicit_maneuver_result_ids: Tuple[str, ...] = ()
    explicit_calculation: Optional[ExplicitCalculationRequest] = None
    include_rag_evidence: bool = True
    allow_llm_interpretation: bool = True
    allow_llm_routing: bool = False
    allow_historical_snapshot: bool = False
    total_deadline_seconds: Optional[float] = Field(None, gt=0.0, le=600.0)
    simulation_scenario_id: Optional[str] = Field(None, min_length=1, max_length=128)
    simulation_session_id: Optional[str] = Field(None, min_length=1, max_length=128)
    expected_simulation_version: Optional[str] = Field(None, min_length=1, max_length=64)
    expected_avoidance_version: Optional[str] = Field(None, min_length=1, max_length=64)

    @field_validator("total_deadline_seconds")
    @classmethod
    def _finite_deadline(cls, v: Optional[float]) -> Optional[float]:
        return _check_finite(v)


class DecisionSupportResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0.0"
    request_id: str
    session_id: str
    context_version: int = Field(..., ge=1)
    generated_at_utc: datetime
    resolved_intent: DecisionIntent
    resolved_entities: Tuple[ResolvedEntitySummary, ...] = ()
    outcome_status: DecisionOutcomeStatus
    direct_answer: str = ""
    authoritative_facts: Tuple[TrustedFact, ...] = ()
    ai_interpretation: Optional[GroundedModelPayload] = None
    risk_summary: Optional[RiskDecisionSummary] = None
    simulation_evidence: Optional[SimulationEvidenceSnapshot] = None
    candidate_comparison: Optional[ManeuverComparisonSummary] = None
    modeled_constraint_outcome: Optional[ModeledConstraintOutcome] = None
    selected_evidence: Tuple[GroundedEvidenceRecord, ...] = ()
    resolved_citations: Tuple[CitationRecord, ...] = ()
    suggested_next_steps: Tuple[str, ...] = ()
    clarification: Optional[ClarificationPrompt] = None
    missing_information: Tuple[str, ...] = ()
    uncertainty_and_limitations: Tuple[str, ...] = ()
    provenance: ContextProvenance = Field(default_factory=ContextProvenance)
    physics_completeness: PhysicsCompletenessState = PhysicsCompletenessState.UNAVAILABLE
    evidence_sufficiency: EvidenceSufficiencyState = EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE
    validation_status: ValidationStatus = ValidationStatus.REJECTED
    is_abstention: bool = False
    server_claim_basis: ClaimBasis = ClaimBasis.UNAVAILABLE_EVIDENCE
    budget: Optional[ContextBudgetSummary] = None
    usage: Optional[TokenUsage] = None
    timings: InferenceTimings = Field(default_factory=InferenceTimings)
    stage_timings_ms: Dict[str, float] = Field(default_factory=dict)
    warnings: Tuple[str, ...] = ()
    error: Optional[AIErrorInfo] = None
