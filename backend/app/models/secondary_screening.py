from datetime import datetime
from enum import Enum
from typing import List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.models.collision import ConjunctionEvent, ScreeningCompleteness
from app.models.maneuver import (
    DynamicsModelType,
    ManeuverCapabilityStatus,
    ManeuverDeltaVInput,
    ManeuverDeltaVSummary,
    ModelDisagreementReport,
    NumericalDiagnosticsReport,
    SimulationSuitabilityStatus,
)
from app.models.optimization import (
    CandidateResult,
    CandidateStatus,
    ClosestApproachResult,
    NominalEncounterReference,
    OptimizationRequest,
    OptimizationSearchProfile,
    OptimizationStatus,
    ParetoFrontierEntry,
)
from app.models.risk import ConjunctionRiskAssessment, RiskLevel
from app.models.satellite import DataFreshness, SatelliteCategory


class FinalAssessmentStatus(str, Enum):
    SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS = "screened_candidate_meets_modeled_constraints"
    SCREENED_CANDIDATE_BELOW_ORIGINAL_TARGET = "screened_candidate_below_original_target"
    SCREENED_CANDIDATE_SECONDARY_CONFLICT = "screened_candidate_secondary_conflict"
    REQUIRES_ADDITIONAL_VALIDATION = "requires_additional_validation"
    INCOMPLETE_SECONDARY_SCREENING = "incomplete_secondary_screening"
    UNSUITABLE_CANDIDATE = "unsuitable_candidate"
    RECONSTRUCTION_UNAVAILABLE = "reconstruction_unavailable"
    NO_SUITABLE_CANDIDATE = "no_suitable_candidate"
    NO_MANEUVER_NEEDED = "no_maneuver_needed"
    PARTIAL_ASSESSMENT = "partial_assessment"
    FAILED = "failed"


class EncounterAssociationStatus(str, Enum):
    IMPROVED_EXISTING = "improved_existing"
    WORSENED_EXISTING = "worsened_existing"
    UNCHANGED_EXISTING = "unchanged_existing"
    NO_LONGER_CROSSING_THRESHOLD = "no_longer_crossing_threshold"
    NEWLY_INTRODUCED = "newly_introduced"
    AMBIGUOUS_ASSOCIATION = "ambiguous_association"
    UNRESOLVED_ENCOUNTER = "unresolved_encounter"


class SecondaryScreeningProfile(str, Enum):
    DEFAULT = "default"
    EXTENDED = "extended"


class SecondaryEncounterComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    association_id: str
    secondary_norad_id: int
    secondary_name: str
    secondary_category: SatelliteCategory
    is_original_conjunction_object: bool = False
    nominal_tca_utc: Optional[datetime] = None
    nominal_separation_km: Optional[float] = Field(None, ge=0.0)
    nominal_relative_speed_km_s: Optional[float] = Field(None, ge=0.0)
    maneuvered_tca_utc: Optional[datetime] = None
    maneuvered_separation_km: Optional[float] = Field(None, ge=0.0)
    maneuvered_relative_speed_km_s: Optional[float] = Field(None, ge=0.0)
    separation_change_km: Optional[float] = None
    association_status: EncounterAssociationStatus
    crosses_reporting_threshold: bool = False
    violates_secondary_constraint: bool = False
    search_completeness: ScreeningCompleteness
    maneuvered_risk_assessment: Optional[ConjunctionRiskAssessment] = None
    nominal_risk_assessment: Optional[ConjunctionRiskAssessment] = None
    warnings: Tuple[str, ...] = ()


class CatalogCoverageSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    objects_considered: int = Field(0, ge=0)
    eligible_objects: int = Field(0, ge=0)
    excluded_objects: int = Field(0, ge=0)
    fully_assessed_objects: int = Field(0, ge=0)
    partially_assessed_objects: int = Field(0, ge=0)
    unexamined_objects: int = Field(0, ge=0)
    invalid_intervals: int = Field(0, ge=0)
    unresolved_intervals: int = Field(0, ge=0)
    conservative_exclusions: int = Field(0, ge=0)
    heuristic_exclusions: int = Field(0, ge=0)
    broad_phase_time_seconds: float = Field(0.0, ge=0.0)
    narrow_phase_time_seconds: float = Field(0.0, ge=0.0)
    reconstruction_time_seconds: float = Field(0.0, ge=0.0)
    propagation_evaluations: int = Field(0, ge=0)
    dynamics_evaluations: int = Field(0, ge=0)
    closest_approach_evaluations: int = Field(0, ge=0)
    served_from_cache: bool = False


class SecondaryScreeningRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    finalist_ref_id: str
    screening_horizon_hours: float = Field(24.0, gt=0.0, le=72.0)
    secondary_threshold_km: float = Field(15.0, gt=0.0, le=100.0)
    min_secondary_separation_km: float = Field(5.0, gt=0.0, le=100.0)
    max_acceptable_risk_level: RiskLevel = RiskLevel.HIGH
    target_original_separation_km: Optional[float] = Field(None, gt=0.0)
    profile: SecondaryScreeningProfile = SecondaryScreeningProfile.DEFAULT
    max_wall_clock_seconds: float = Field(15.0, gt=0.0, le=60.0)
    diagnostic_mode: bool = False


class SecondaryScreeningResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    screening_id: str
    computation_id: str
    finalist_ref_id: str
    candidate_id: str
    dataset_id: str
    dataset_metadata_digest: str
    target_norad_id: int
    burn_time_utc: datetime
    delta_v: ManeuverDeltaVSummary
    observation_start_utc: datetime
    observation_end_utc: datetime
    secondary_threshold_km: float
    effective_detection_threshold_km: float = Field(15.0, gt=0.0)
    min_secondary_separation_km: float
    max_acceptable_risk_level: RiskLevel
    bound_target_original_separation_km: Optional[float] = None
    effective_target_original_separation_km: Optional[float] = None
    final_status: FinalAssessmentStatus
    capability_status: ManeuverCapabilityStatus = ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL
    original_encounter_comparison: Optional[SecondaryEncounterComparison] = None
    secondary_encounters: Tuple[SecondaryEncounterComparison, ...] = ()
    total_secondary_encounters_detected: int = Field(0, ge=0)
    truncated_secondary_encounters: int = Field(0, ge=0)
    newly_introduced_count: int = Field(0, ge=0)
    worsened_existing_count: int = Field(0, ge=0)
    improved_existing_count: int = Field(0, ge=0)
    conflict_count: int = Field(0, ge=0)
    max_secondary_risk_score: Optional[float] = None
    max_secondary_risk_level: Optional[RiskLevel] = None
    coverage: CatalogCoverageSummary
    completeness: ScreeningCompleteness
    reconstruction_consistency_passed: bool = True
    reconstruction_position_error_km: Optional[float] = None
    reconstruction_separation_error_km: Optional[float] = None
    reconstruction_tca_error_seconds: Optional[float] = None
    numerical_diagnostics: Optional[NumericalDiagnosticsReport] = None
    model_disagreement: Optional[ModelDisagreementReport] = None
    reason_codes: Tuple[str, ...] = ()
    total_computation_time_seconds: float = Field(0.0, ge=0.0)
    cleanup_time_seconds: float = Field(0.0, ge=0.0)
    peak_engine_owned_bytes: int = Field(0, ge=0)
    secondary_screening_algorithm_version: str
    final_assessment_algorithm_version: str
    not_yet_secondary_screened: bool = False
    expires_at_utc: datetime
    warnings: Tuple[str, ...] = ()
    scientific_limitations: Tuple[str, ...] = ()


class PublicRiskAssessRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    conjunction_event_ids: List[str] = Field(..., min_length=1, max_length=100)
    reference_time_utc: Optional[datetime] = None


class PublicManeuverSimulateRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    conjunction_event_id: str
    dataset_id: Optional[str] = None
    target_norad_id: int = Field(..., gt=0)
    maneuver_time_utc: datetime
    horizon_hours: float = Field(24.0, gt=0.0, le=72.0)
    delta_v: ManeuverDeltaVInput
    dynamics_model: DynamicsModelType = DynamicsModelType.CENTRAL_PLUS_J2
    evaluation_reference_time_utc: Optional[datetime] = None
    output_step_seconds: int = Field(60, ge=1, le=3600)


class PublicManeuverOptimizeRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    conjunction_event_id: str
    dataset_id: Optional[str] = None
    target_norad_id: int = Field(..., gt=0)
    secondary_norad_id: int = Field(..., gt=0)
    burn_window_start_utc: datetime
    burn_window_end_utc: datetime
    evaluation_horizon_hours: float = Field(24.0, gt=0.0, le=72.0)
    min_delta_v_m_s: float = Field(0.1, gt=0.0, le=100.0)
    max_delta_v_m_s: float = Field(10.0, gt=0.0, le=100.0)
    target_separation_km: float = Field(10.0, gt=0.0)
    lead_time_seconds: float = Field(0.0, ge=0.0, allow_inf_nan=False)
    permitted_directions: Optional[Tuple[str, ...]] = None
    search_profile: OptimizationSearchProfile = OptimizationSearchProfile.DEFAULT
    max_candidates: int = Field(48, ge=1, le=200)
    max_wall_clock_seconds: float = Field(30.0, gt=0.0, le=60.0)
    dynamics_model: DynamicsModelType = DynamicsModelType.CENTRAL_PLUS_J2
    evaluation_reference_time_utc: Optional[datetime] = None


class PublicFinalistSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    finalist_ref_id: str
    candidate_id: str
    burn_time_utc: datetime
    delta_v: ManeuverDeltaVSummary
    post_maneuver_closest_approach: ClosestApproachResult
    suitability_status: SimulationSuitabilityStatus
    candidate_status: CandidateStatus
    not_yet_secondary_screened: bool = True
    expires_at_utc: datetime


class SearchEvidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    requested: OptimizationRequest
    dynamics: DynamicsModelType
    demonstration: bool
    effective_start_utc: datetime
    assessment_end_utc: datetime
    candidate_limit: int
    burn_times_tested: int
    omitted_dimensions: Tuple[str, ...]
    outcomes: dict[str, int]
    freshness: Tuple[DataFreshness, DataFreshness]
    best_valid_minimum_km: Optional[float]


class PublicManeuverOptimizeResponse(BaseModel):
    dataset_id: str
    search_evidence: Optional[SearchEvidence] = None
    model_config = ConfigDict(frozen=True)

    result_id: str
    optimization_id: str
    status: OptimizationStatus
    nominal_reference: Optional[NominalEncounterReference] = None
    candidates_evaluated: int
    candidates_suitable: int
    candidates_pareto_optimal: int
    pareto_frontier: Tuple[ParetoFrontierEntry, ...] = ()
    selected_min_dv: Optional[CandidateResult] = None
    selected_max_separation: Optional[CandidateResult] = None
    selected_balanced: Optional[CandidateResult] = None
    selected_below_target: Optional[CandidateResult] = None
    all_candidates: Tuple[CandidateResult, ...] = ()
    finalist_references: Tuple[PublicFinalistSummary, ...] = ()
    total_computation_time_seconds: float
    global_budget_exhausted: bool
    algorithm_version: str
    expires_at_utc: datetime
    warnings: Tuple[str, ...] = ()
    scientific_limitations: Tuple[str, ...] = ()


class FinalManeuverAssessmentRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    conjunction_event_id: str
    dataset_id: Optional[str] = None
    target_norad_id: int = Field(..., gt=0)
    secondary_norad_id: int = Field(..., gt=0)
    burn_window_start_utc: datetime
    burn_window_end_utc: datetime
    evaluation_horizon_hours: float = Field(24.0, gt=0.0, le=72.0)
    min_delta_v_m_s: float = Field(0.1, gt=0.0, le=100.0)
    max_delta_v_m_s: float = Field(10.0, gt=0.0, le=100.0)
    target_separation_km: float = Field(10.0, gt=0.0)
    secondary_threshold_km: float = Field(15.0, gt=0.0, le=100.0)
    min_secondary_separation_km: float = Field(5.0, gt=0.0, le=100.0)
    max_acceptable_risk_level: RiskLevel = RiskLevel.HIGH
    lead_time_seconds: float = Field(0, ge=0, allow_inf_nan=False)
    permitted_directions: Optional[Tuple[str, ...]] = None
    max_finalists_to_screen: int = Field(3, ge=1, le=5)
    search_profile: OptimizationSearchProfile = OptimizationSearchProfile.DEFAULT
    max_candidates: int = Field(48, ge=1, le=200)
    max_wall_clock_seconds: float = Field(60.0, gt=0.0, le=120.0)
    dynamics_model: DynamicsModelType = DynamicsModelType.CENTRAL_PLUS_J2
    evaluation_reference_time_utc: Optional[datetime] = None


class FinalManeuverAssessmentResponse(BaseModel):
    search_evidence: Optional[SearchEvidence] = None
    model_config = ConfigDict(frozen=True)

    result_id: str
    assessment_id: str
    conjunction_event_id: str
    dataset_id: str
    dataset_metadata_digest: str
    evaluation_reference_time_utc: datetime
    original_catalog_encounter: ConjunctionEvent
    original_risk_assessment: ConjunctionRiskAssessment
    canonical_nominal_encounter: Optional[NominalEncounterReference] = None
    optimization_status: OptimizationStatus
    candidates_evaluated: int = 0
    candidates_suitable: int = 0
    selected_candidate: Optional[CandidateResult] = None
    selected_burn_time_utc: Optional[datetime] = None
    selected_delta_v: Optional[ManeuverDeltaVSummary] = None
    original_tca_utc: datetime
    maneuvered_tca_utc: Optional[datetime] = None
    representation_consistent_improvement_km: Optional[float] = None
    secondary_screening: Optional[SecondaryScreeningResult] = None
    newly_introduced_encounters: Tuple[SecondaryEncounterComparison, ...] = ()
    worsened_existing_encounters: Tuple[SecondaryEncounterComparison, ...] = ()
    evaluated_finalist_outcomes: Tuple[SecondaryScreeningResult, ...] = ()
    unprocessed_finalists_count: int = Field(0, ge=0)
    assessment_completeness: str = "complete"
    catalog_coverage: Optional[CatalogCoverageSummary] = None
    screening_completeness: Optional[ScreeningCompleteness] = None
    candidate_suitability: Optional[SimulationSuitabilityStatus] = None
    final_status: FinalAssessmentStatus
    capability_status: ManeuverCapabilityStatus = ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL
    numerical_diagnostics: Optional[NumericalDiagnosticsReport] = None
    model_disagreement: Optional[ModelDisagreementReport] = None
    data_freshness: DataFreshness
    data_source_status: str
    execution_time_seconds: float = Field(0.0, ge=0.0)
    reason_codes: Tuple[str, ...] = ()
    expires_at_utc: datetime
    warnings: Tuple[str, ...] = ()
    scientific_limitations: Tuple[str, ...] = ()
    maneuver_algorithm_version: str
    optimization_algorithm_version: str
    secondary_screening_algorithm_version: str
    final_assessment_algorithm_version: str


class PublicResultEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True)

    result_id: str
    result_type: str
    expires_at_utc: datetime
    dependent_reconstruction_ids: Tuple[str, ...] = ()
    estimated_bytes: int = Field(0, ge=0)
    optimization_result: Optional[PublicManeuverOptimizeResponse] = None
    secondary_screening_result: Optional[SecondaryScreeningResult] = None
    final_assessment_result: Optional[FinalManeuverAssessmentResponse] = None
