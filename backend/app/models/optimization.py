from datetime import datetime
from enum import Enum
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.models.collision import ScreeningCompleteness
from app.models.maneuver import (
    ContinuousDomainStatus,
    DynamicsConstantsSummary,
    FrozenOrbitalRecordSnapshot,
    ImmutableCartesianPosition,
    ImmutableCartesianVelocity,
    IntegrationStatus,
    ManeuverDeltaVSummary,
    ModelDisagreementReport,
    NumericalDiagnosticsReport,
    OrbitalStateVector,
    ReliabilityConfigSnapshot,
    SimulationSuitabilityStatus,
    SolverSettingsSummary,
)


class CandidateStatus(str, Enum):
    SUITABLE_TARGET_MET = "suitable_target_met"
    SUITABLE_BELOW_TARGET = "suitable_below_target"
    REQUIRES_ADDITIONAL_VALIDATION = "requires_additional_validation"
    UNSUITABLE = "unsuitable"
    INVALID = "invalid"
    INCOMPLETE = "incomplete"


class OptimizationStatus(str, Enum):
    NO_MANEUVER_NEEDED = "no_maneuver_needed"
    SUITABLE_CANDIDATES_FOUND = "suitable_candidates_found"
    NO_SUITABLE_CANDIDATE = "no_suitable_candidate"
    PARTIAL_SEARCH = "partial_search"
    FAILED = "failed"


class ClosestApproachStatus(str, Enum):
    CONVERGED = "converged"
    BOUNDARY_MINIMUM = "boundary_minimum"
    MULTIPLE_MINIMA = "multiple_minima"
    UNRESOLVED = "unresolved"
    PROPAGATION_FAILED = "propagation_failed"


class ClosestApproachResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    tca_utc: Optional[datetime] = None
    tca_elapsed_seconds: Optional[float] = None
    minimum_separation_km: Optional[float] = Field(None, ge=0.0)
    relative_speed_km_s: Optional[float] = Field(None, ge=0.0)
    primary_position_gcrs_km: Optional[ImmutableCartesianPosition] = None
    primary_velocity_gcrs_km_s: Optional[ImmutableCartesianVelocity] = None
    secondary_position_gcrs_km: Optional[ImmutableCartesianPosition] = None
    secondary_velocity_gcrs_km_s: Optional[ImmutableCartesianVelocity] = None
    best_sampled_separation_km: Optional[float] = Field(None, ge=0.0)
    best_sampled_tca_utc: Optional[datetime] = None
    status: ClosestApproachStatus
    refinement_iterations: int = Field(..., ge=0)
    function_evaluations: int = Field(..., ge=0)
    subdivisions_performed: int = Field(0, ge=0)
    achieved_time_tolerance_seconds: Optional[float] = None
    is_global_minimum: bool = False
    all_minima_count: int = Field(0, ge=0)
    refined_local_minimum_count: int = Field(0, ge=0)
    conservatively_excluded_intervals: int = Field(0, ge=0)
    heuristically_excluded_intervals: int = Field(0, ge=0)
    heuristically_evaluated_intervals: int = Field(0, ge=0)
    unresolved_intervals: int = Field(0, ge=0)
    invalid_intervals: int = Field(0, ge=0)
    has_invalid_coverage: bool = False
    has_unresolved_coverage: bool = False
    coverage_note: str = ""
    warnings: Tuple[str, ...] = ()


class BurnTimeConsistencyRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    burn_time_utc: datetime
    position_diff_at_burn_km: float = Field(..., ge=0.0)
    velocity_diff_at_burn_km_s: float = Field(..., ge=0.0)
    max_shared_position_diff_km: float = Field(..., ge=0.0)
    local_nominal_separation_km: Optional[float] = Field(None, ge=0.0)
    local_nominal_tca_utc: Optional[datetime] = None
    separation_disagreement_km: Optional[float] = Field(None, ge=0.0)
    tca_disagreement_seconds: Optional[float] = Field(None, ge=0.0)
    consistent: bool


class NominalEncounterReference(BaseModel):
    model_config = ConfigDict(frozen=True)

    baseline_closest_approach: ClosestApproachResult
    evaluation_window_start_utc: datetime
    evaluation_window_end_utc: datetime
    baseline_integration_status: IntegrationStatus
    baseline_suitability_status: SimulationSuitabilityStatus
    secondary_norad_id: int
    original_sgp4_tca_utc: datetime
    original_sgp4_separation_km: float = Field(..., ge=0.0)
    baseline_function_evaluations: int = Field(..., ge=0)
    cross_burn_max_separation_disagreement_km: Optional[float] = Field(None, ge=0.0)
    cross_burn_max_tca_disagreement_seconds: Optional[float] = Field(None, ge=0.0)
    cross_burn_max_position_disagreement_km: float = Field(0.0, ge=0.0)
    burn_time_consistency: Tuple[BurnTimeConsistencyRecord, ...] = ()


class CandidateResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: str
    burn_time_utc: datetime
    delta_v: ManeuverDeltaVSummary
    post_maneuver_closest_approach: ClosestApproachResult
    nominal_reference_separation_km: Optional[float] = Field(None, ge=0.0)
    separation_improvement_km: Optional[float] = None
    separation_improvement_fraction: Optional[float] = None
    integration_status: IntegrationStatus
    continuous_domain_status: ContinuousDomainStatus
    suitability_status: SimulationSuitabilityStatus
    candidate_status: CandidateStatus
    nominal_consistency_passed: bool = True
    nominal_pos_diff_at_burn_km: float = Field(0.0, ge=0.0)
    nominal_separation_disagreement_km: Optional[float] = Field(None, ge=0.0)
    is_pareto_optimal: bool = False
    not_yet_secondary_screened: bool = True
    function_evaluations: int = Field(..., ge=0)
    computation_time_seconds: float = Field(..., ge=0.0)
    warnings: Tuple[str, ...] = ()


class FinalistReconstructionRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    reconstruction_id: str
    candidate_id: str
    dataset_id: str
    dataset_metadata_digest: str
    dataset_token_digest: str
    target_record_snapshot: FrozenOrbitalRecordSnapshot
    secondary_record_snapshot: FrozenOrbitalRecordSnapshot
    conjunction_event_id: str
    conjunction_evidence_id: str
    conjunction_original_tca_utc: datetime
    conjunction_original_separation_km: float = Field(..., ge=0.0)
    conjunction_post_tca_observation_hours: float = Field(..., ge=0.0)
    conjunction_refinement_status: Optional[str] = None
    conjunction_screening_completeness: Optional[ScreeningCompleteness] = None
    evaluation_reference_time_utc: datetime
    burn_time_utc: datetime
    observation_start_utc: datetime
    observation_end_utc: datetime
    canonical_observation_start_utc: datetime
    canonical_observation_end_utc: datetime
    canonical_initial_state: OrbitalStateVector
    canonical_dynamics: DynamicsConstantsSummary
    canonical_solver_settings: SolverSettingsSummary
    bound_target_separation_km: float = Field(..., gt=0.0)
    initial_pre_maneuver_state: OrbitalStateVector
    delta_v: ManeuverDeltaVSummary
    dynamics: DynamicsConstantsSummary
    solver_settings: SolverSettingsSummary
    reliability_config: ReliabilityConfigSnapshot
    simulation_id: str
    maneuver_algorithm_version: str
    optimization_algorithm_version: str
    post_maneuver_closest_approach: ClosestApproachResult
    model_disagreement: ModelDisagreementReport
    numerical_diagnostics: NumericalDiagnosticsReport
    suitability_status: SimulationSuitabilityStatus
    candidate_status: CandidateStatus
    not_yet_secondary_screened: bool = True
    expires_at_utc: datetime


class ReconstructedFinalistResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    reconstruction_id: str
    candidate_id: str
    reconstructed_closest_approach: ClosestApproachResult
    sample_timestamps_utc: Tuple[datetime, ...] = ()
    sample_positions_gcrs_km: Tuple[ImmutableCartesianPosition, ...] = ()
    sample_velocities_gcrs_km_s: Tuple[ImmutableCartesianVelocity, ...] = ()
    max_position_diff_vs_original_km: Optional[float] = Field(None, ge=0.0)
    separation_diff_vs_original_km: Optional[float] = Field(None, ge=0.0)
    tca_diff_vs_original_seconds: Optional[float] = Field(None, ge=0.0)
    not_yet_secondary_screened: bool = True


class ParetoFrontierEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: str
    delta_v_magnitude_m_s: float = Field(..., ge=0.0)
    post_maneuver_separation_km: float = Field(..., ge=0.0)


class OptimizationSearchProfile(str, Enum):
    DEFAULT = "default"
    EXTENDED = "extended"


class OptimizationRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_norad_id: int = Field(..., gt=0)
    secondary_norad_id: int = Field(..., gt=0)
    conjunction_event_id: str
    burn_window_start_utc: datetime
    burn_window_end_utc: datetime
    evaluation_horizon_hours: float = Field(24.0, gt=0.0, le=72.0)
    min_delta_v_m_s: float = Field(0.1, gt=0.0)
    max_delta_v_m_s: float = Field(10.0, gt=0.0)
    target_separation_km: float = Field(10.0, gt=0.0)
    lead_time_seconds: float = Field(0.0, ge=0.0)
    permitted_directions: Optional[Tuple[str, ...]] = None
    search_profile: OptimizationSearchProfile = OptimizationSearchProfile.DEFAULT
    max_candidates: int = Field(100, ge=1, le=1000)
    max_wall_clock_seconds: float = Field(60.0, gt=0.0)
    max_total_numerical_evaluations: Optional[int] = Field(None, ge=100)


class OptimizationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    optimization_id: str
    status: OptimizationStatus
    nominal_reference: Optional[NominalEncounterReference] = None
    candidates_generated: int = Field(0, ge=0)
    candidates_evaluated: int = Field(0, ge=0)
    candidates_completed: int = Field(0, ge=0)
    candidates_failed_or_incomplete: int = Field(0, ge=0)
    candidates_unprocessed: int = Field(0, ge=0)
    candidates_suitable: int = Field(0, ge=0)
    candidates_pareto_optimal: int = Field(0, ge=0)
    pareto_frontier: Tuple[ParetoFrontierEntry, ...] = ()
    selected_min_dv: Optional[CandidateResult] = None
    selected_max_separation: Optional[CandidateResult] = None
    selected_balanced: Optional[CandidateResult] = None
    selected_below_target: Optional[CandidateResult] = None
    all_candidates: Tuple[CandidateResult, ...] = ()
    finalist_reconstructions: Tuple[FinalistReconstructionRecord, ...] = ()
    numerical_dynamics_evaluations: int = Field(0, ge=0)
    closest_approach_evaluations: int = Field(0, ge=0)
    closest_approach_subdivisions: int = Field(0, ge=0)
    baseline_and_assessment_evaluations: int = Field(0, ge=0)
    cached_secondary_evaluations: int = Field(0, ge=0)
    fresh_secondary_evaluations: int = Field(0, ge=0)
    total_function_evaluations: int = Field(0, ge=0)
    total_computation_time_seconds: float = Field(0.0, ge=0.0)
    cleanup_time_seconds: float = Field(0.0, ge=0.0)
    peak_engine_owned_bytes: int = Field(0, ge=0)
    search_profile_used: OptimizationSearchProfile = OptimizationSearchProfile.DEFAULT
    global_budget_exhausted: bool = False
    omitted_dimensions: Tuple[str, ...] = ()
    maneuver_algorithm_version: str = ""
    algorithm_version: str = ""
    warnings: Tuple[str, ...] = ()
    scientific_limitations: Tuple[str, ...] = ()