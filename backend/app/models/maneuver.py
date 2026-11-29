from datetime import datetime
from enum import Enum
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.models.collision import ScreeningCompleteness
from app.models.satellite import DataFreshness, SatelliteCategory


class DynamicsModelType(str, Enum):
    CENTRAL_GRAVITY_ONLY = "central_gravity"
    CENTRAL_PLUS_J2 = "central_plus_j2"


class ManeuverInputFrame(str, Enum):
    RTN = "rtn"
    GCRS = "gcrs"


class ManeuverCapabilityStatus(str, Enum):
    UNVERIFIED_HYPOTHETICAL = "unverified_hypothetical"


class IntegrationStatus(str, Enum):
    COMPLETED = "completed"
    EARTH_INTERSECTION_TERMINATED = "earth_intersection_terminated"
    UNSUPPORTED_REGIME_TERMINATED = "unsupported_regime_terminated"
    EVALUATION_BUDGET_EXCEEDED = "evaluation_budget_exceeded"
    DOMAIN_UNRESOLVED = "domain_unresolved"
    FAILED = "failed"


class ContinuousDomainStatus(str, Enum):
    VALID = "valid"
    EARTH_INTERSECTION = "earth_intersection"
    RADIUS_OUT_OF_DOMAIN = "radius_out_of_domain"
    UNRESOLVED = "unresolved"
    NOT_EVALUATED = "not_evaluated"


class ModelDisagreementStatus(str, Enum):
    ACCEPTABLE = "acceptable"
    ELEVATED = "elevated"
    EXCESSIVE = "excessive"
    UNAVAILABLE = "unavailable"
    INSUFFICIENT_COVERAGE = "insufficient_coverage"


class SimulationSuitabilityStatus(str, Enum):
    SUITABLE_FOR_FURTHER_ASSESSMENT = "suitable_for_further_assessment"
    REQUIRES_ADDITIONAL_VALIDATION = "requires_additional_validation"
    UNSUITABLE_EXCESSIVE_DISAGREEMENT = "unsuitable_excessive_disagreement"
    UNSUITABLE_FAILED_OR_TERMINATED = "unsuitable_failed_or_terminated"
    UNSUITABLE_INSUFFICIENT_VALIDATION = "unsuitable_insufficient_validation"


class ManeuverDeltaVInput(BaseModel):
    model_config = ConfigDict(frozen=True)

    radial_m_s: Optional[float] = None
    along_track_m_s: Optional[float] = None
    cross_track_m_s: Optional[float] = None
    gcrs_x_m_s: Optional[float] = None
    gcrs_y_m_s: Optional[float] = None
    gcrs_z_m_s: Optional[float] = None


class ManeuverDeltaVSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_frame: ManeuverInputFrame
    radial_m_s: float
    along_track_m_s: float
    cross_track_m_s: float
    gcrs_x_m_s: float
    gcrs_y_m_s: float
    gcrs_z_m_s: float
    gcrs_vx_km_s: float
    gcrs_vy_km_s: float
    gcrs_vz_km_s: float
    magnitude_m_s: float = Field(..., ge=0.0)
    magnitude_km_s: float = Field(..., ge=0.0)


class ImmutableCartesianPosition(BaseModel):
    model_config = ConfigDict(frozen=True)

    x_km: float
    y_km: float
    z_km: float


class ImmutableCartesianVelocity(BaseModel):
    model_config = ConfigDict(frozen=True)

    vx_km_s: float
    vy_km_s: float
    vz_km_s: float
    speed_km_s: float = Field(..., ge=0.0)


class OrbitalStateVector(BaseModel):
    model_config = ConfigDict(frozen=True)

    timestamp_utc: datetime
    position_gcrs_km: ImmutableCartesianPosition
    velocity_gcrs_km_s: ImmutableCartesianVelocity


class TrajectorySamples(BaseModel):
    model_config = ConfigDict(frozen=True)

    timestamps_utc: Tuple[datetime, ...]
    positions_gcrs_km: Tuple[ImmutableCartesianPosition, ...]
    velocities_gcrs_km_s: Tuple[ImmutableCartesianVelocity, ...]


class DeviationMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_position_diff_km: float = Field(..., ge=0.0)
    final_position_diff_km: Optional[float] = None
    tca_position_diff_km: Optional[float] = None
    max_velocity_diff_km_s: float = Field(..., ge=0.0)
    final_velocity_diff_km_s: Optional[float] = None
    tca_velocity_diff_km_s: Optional[float] = None


class ModelDisagreementReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: ModelDisagreementStatus
    metrics: Optional[DeviationMetrics] = None
    relative_to_original_separation: Optional[float] = None
    relative_to_maneuver_displacement: Optional[float] = None
    propagation_duration_hours: float
    assessment_samples_total: int = 0
    assessment_samples_valid: int = 0
    assessment_coverage_fraction: float = 0.0
    extrema_refined: bool = False
    threshold_boundary_unresolved: bool = False
    warnings: Tuple[str, ...] = ()
    note: str


class NumericalDiagnosticsReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    finite_state_valid: bool
    continuous_domain_status: ContinuousDomainStatus
    diagnostics_passed: bool
    convergence_verified: bool = False
    baseline_max_rel_energy_drift: Optional[float] = None
    baseline_max_rel_angmom_drift: Optional[float] = None
    maneuvered_max_rel_energy_drift: Optional[float] = None
    maneuvered_max_rel_angmom_drift: Optional[float] = None
    zero_dv_equivalence_verified: Optional[bool] = None
    derivative_consistency_error_km_s: Optional[float] = None
    small_maneuver_near_resolution: bool = False
    warnings: Tuple[str, ...] = ()


class SolverSettingsSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    integrator: str = "DOP853"
    rtol: float
    atol_position_km: float
    atol_velocity_km_s: float
    max_step_seconds: float
    max_evaluations: int
    max_integration_steps: int


class ReliabilityConfigSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    min_supported_radius_km: float
    max_supported_radius_km: float
    max_delta_v_m_s: float
    max_horizon_hours: float
    acceptable_pos_km: float
    excessive_pos_km: float
    acceptable_vel_km_s: float
    excessive_vel_km_s: float
    rel_sep_max: float
    rel_disp_max: float
    domain_max_subdivisions: int
    domain_max_intervals: int
    domain_timeout_seconds: float
    max_internal_assessment_samples: int
    max_batch_eval_samples: int


class DynamicsConstantsSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    dynamics_model: DynamicsModelType
    coordinate_frame: str = "GCRS"
    mu_earth_km3_s2: float
    re_earth_km: float
    rb_earth_km: float
    j2_coefficient: float
    earth_symmetry_axis_gcrs: Tuple[float, float, float]
    earth_axis_methodology: str
    omitted_perturbations: Tuple[str, ...] = ()


class FrozenOrbitalRecordSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    object_name: str
    norad_cat_id: int
    category: SatelliteCategory
    orbital_epoch_utc: Optional[str] = None
    retrieved_at_utc: datetime
    data_source_status: str
    freshness: DataFreshness
    raw_omm_items: Tuple[Tuple[str, str], ...]


class ImmutableSimulationContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    context_id: str
    context_instance_id: str
    dataset_id: str
    dataset_metadata_digest: str
    dataset_token_digest: str
    target_norad_id: int
    target_object_name: str
    target_category: SatelliteCategory
    orbital_epoch_utc: Optional[str] = None
    retrieved_at_utc: datetime
    data_source_status: str
    freshness: DataFreshness
    raw_omm_items: Tuple[Tuple[str, str], ...]
    target_record_snapshot: FrozenOrbitalRecordSnapshot
    secondary_record_snapshot: Optional[FrozenOrbitalRecordSnapshot] = None
    maneuver_time_utc: datetime
    evaluation_reference_time_utc: datetime
    simulation_start_utc: datetime
    simulation_end_utc: datetime
    initial_pre_maneuver_state: OrbitalStateVector
    dynamics: DynamicsConstantsSummary
    solver_settings: SolverSettingsSummary
    reliability_config: ReliabilityConfigSnapshot
    conjunction_event_id: Optional[str] = None
    conjunction_evidence_id: Optional[str] = None
    conjunction_original_tca_utc: Optional[datetime] = None
    conjunction_original_separation_km: Optional[float] = None
    conjunction_post_tca_observation_hours: Optional[float] = None
    conjunction_refinement_status: Optional[str] = None
    conjunction_screening_completeness: Optional[ScreeningCompleteness] = None
    algorithm_version: str
    offline_mode: bool


class ManeuverSimulationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    simulation_id: str
    context_id: str
    dataset_id: str
    target_norad_id: int
    target_object_name: str
    target_category: SatelliteCategory
    conjunction_event_id: Optional[str] = None
    capability_status: ManeuverCapabilityStatus
    maneuver_time_utc: datetime
    evaluation_reference_time_utc: datetime
    simulation_start_utc: datetime
    simulation_end_utc: datetime
    actual_completed_duration_seconds: float = Field(..., ge=0.0)
    validated_interval_end_seconds: float = Field(..., ge=0.0)
    initial_pre_maneuver_state: OrbitalStateVector
    initial_post_maneuver_state: OrbitalStateVector
    delta_v: ManeuverDeltaVSummary
    baseline_numerical_trajectory: TrajectorySamples
    maneuvered_numerical_trajectory: TrajectorySamples
    sgp4_reference_trajectory: Optional[TrajectorySamples] = None
    maneuver_induced_deviations: Optional[DeviationMetrics] = None
    model_disagreement: ModelDisagreementReport
    numerical_diagnostics: NumericalDiagnosticsReport
    integration_status: IntegrationStatus
    termination_timestamp_utc: Optional[datetime] = None
    termination_time_uncertainty_seconds: Optional[float] = None
    termination_reason: Optional[str] = None
    baseline_solver_evaluations: int = Field(..., ge=0)
    maneuvered_solver_evaluations: int = Field(..., ge=0)
    baseline_reused_from_cache: bool
    numerical_validation_passed: bool
    suitability_status: SimulationSuitabilityStatus
    dynamics: DynamicsConstantsSummary
    solver_settings: SolverSettingsSummary
    orbital_epoch_utc: Optional[str] = None
    retrieved_at_utc: datetime
    data_source_status: str
    freshness: DataFreshness
    algorithm_version: str
    warnings: Tuple[str, ...] = ()
    scientific_limitations: Tuple[str, ...] = ()
