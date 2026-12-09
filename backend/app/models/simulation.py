"""
Pydantic models and API contracts for the Collision Simulation Laboratory (Step 7).
"""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class SimulationMode(str, Enum):
    PREDICTED_CLOSE_APPROACH = "predicted_close_approach"
    HYPOTHETICAL_COLLISION = "hypothetical_collision"


class SimulationSourceType(str, Enum):
    TRUSTED_CONJUNCTION = "trusted_conjunction"
    ARCHIVED_DEMO = "archived_demo"


class SimulationFrame(str, Enum):
    GCRS = "gcrs"
    ENCOUNTER_LOCAL = "encounter_local"
    ITRF = "itrf"


class SimulationObjectRole(str, Enum):
    PRIMARY = "primary"
    SECONDARY = "secondary"


class SimulationScenarioStatus(str, Enum):
    READY = "ready"
    PARTIAL = "partial"
    EXPIRED = "expired"


class PhysicalVsDisplayMetadata(BaseModel):
    physical_radii_km: Dict[str, float]
    display_scale_note: str
    symbolic_model_ids: Dict[str, str]
    orientation_convention: str


class EncounterLocalFrameBasis(BaseModel):
    frame_name: str = "ENCOUNTER_LOCAL"
    origin_description: str
    origin_gcrs_km: Tuple[float, float, float]
    origin_velocity_gcrs_km_s: Tuple[float, float, float]
    x_axis_gcrs: Tuple[float, float, float]
    y_axis_gcrs: Tuple[float, float, float]
    z_axis_gcrs: Tuple[float, float, float]
    degenerate_fallback_used: bool = False
    velocity_note: str


class HypotheticalCollisionAssumption(BaseModel):
    modified_object_role: SimulationObjectRole = SimulationObjectRole.SECONDARY
    modified_norad_cat_id: int
    applied_displacement_km: Tuple[float, float, float]
    applied_displacement_magnitude_km: float
    taper_function: str
    original_miss_distance_km: float
    hypothetical_miss_distance_km: float
    hypothetical_impact_time_utc: datetime
    limitations: List[str]


class Step8PlaybackExtension(BaseModel):
    tca_utc: datetime
    window_start_utc: datetime
    window_end_utc: datetime
    recommended_step_seconds: float
    tca_offset_seconds: float


class Step9ImpactExtension(BaseModel):
    impact_time_utc: Optional[datetime] = None
    impact_location_gcrs_km: Optional[Tuple[float, float, float]] = None
    pre_impact_primary_velocity_gcrs_km_s: Optional[Tuple[float, float, float]] = None
    pre_impact_secondary_velocity_gcrs_km_s: Optional[Tuple[float, float, float]] = None
    illustrative_mass_kg: Dict[str, float]
    deterministic_seed: int
    fragmentation_model_id: str = "nasa_standard_breakup_illustrative_v1"


class Step10AvoidanceExtension(BaseModel):
    maneuverable_roles: List[SimulationObjectRole]
    recommended_maneuver_role: Optional[SimulationObjectRole] = None
    avoidance_trajectory_slot_available: bool = True


class SimulationSourceMetadata(BaseModel):
    source_type: SimulationSourceType
    source_label: str
    event_id: str
    dataset_id: Optional[str] = None
    job_id: Optional[str] = None
    evaluation_reference_time_utc: datetime
    screening_completeness: str
    orbital_element_ages_days: Dict[str, Optional[float]]
    original_tca_utc: datetime
    original_miss_distance_km: float
    original_relative_velocity_km_s: float
    original_risk_score: Optional[float] = None
    original_risk_classification: Optional[str] = None
    scientific_confidence: Optional[str] = None


class SimulationObjectMetadata(BaseModel):
    norad_cat_id: int
    object_name: str
    category: str
    role: SimulationObjectRole
    epoch: Optional[str] = None
    orbital_element_age_days: Optional[float] = None
    symbolic_model_id: str


class SimulationScenarioMetadata(BaseModel):
    scenario_id: str
    mode: SimulationMode
    status: SimulationScenarioStatus
    created_at_utc: datetime
    expires_at_utc: datetime
    window_before_seconds: float
    window_after_seconds: float
    step_seconds: float
    sample_count: int
    primary_object: SimulationObjectMetadata
    secondary_object: SimulationObjectMetadata
    source: SimulationSourceMetadata
    encounter_local_frame: EncounterLocalFrameBasis
    hypothetical_assumption: Optional[HypotheticalCollisionAssumption] = None
    physical_vs_display: PhysicalVsDisplayMetadata
    step8_playback: Step8PlaybackExtension
    step9_impact: Step9ImpactExtension
    step10_avoidance: Step10AvoidanceExtension
    warnings: List[str] = Field(default_factory=list)
    scientific_disclaimer: str


class SimulationTrajectorySample(BaseModel):
    t_utc: datetime
    t_rel_tca_seconds: float
    is_tca: bool = False
    primary_gcrs_km: Optional[Tuple[float, float, float]] = None
    primary_vel_gcrs_km_s: Optional[Tuple[float, float, float]] = None
    secondary_gcrs_km: Optional[Tuple[float, float, float]] = None
    secondary_vel_gcrs_km_s: Optional[Tuple[float, float, float]] = None
    primary_local_km: Optional[Tuple[float, float, float]] = None
    secondary_local_km: Optional[Tuple[float, float, float]] = None
    primary_itrf_km: Optional[Tuple[float, float, float]] = None
    secondary_itrf_km: Optional[Tuple[float, float, float]] = None
    separation_km: Optional[float] = None
    relative_speed_gcrs_km_s: Optional[float] = None
    primary_orientation_quat: Optional[Tuple[float, float, float, float]] = None
    secondary_orientation_quat: Optional[Tuple[float, float, float, float]] = None
    valid: bool = True
    invalid_reason: Optional[str] = None


class SimulationTrajectoryResponse(BaseModel):
    scenario_id: str
    mode: SimulationMode
    frame: SimulationFrame
    window_start_utc: datetime
    window_end_utc: datetime
    tca_utc: datetime
    step_seconds: float
    sample_count: int
    valid_sample_count: int
    invalid_sample_count: int
    minimum_sampled_separation_km: Optional[float] = None
    minimum_sampled_separation_t_rel_s: Optional[float] = None
    samples: List[SimulationTrajectorySample]
    warnings: List[str] = Field(default_factory=list)


class SimulationFromConjunctionRequest(BaseModel):
    event_id: str = Field(..., min_length=1, max_length=128)
    dataset_id: Optional[str] = Field(default=None, max_length=128)
    job_id: Optional[str] = Field(default=None, max_length=128)
    mode: SimulationMode = SimulationMode.PREDICTED_CLOSE_APPROACH
    window_before_seconds: float = Field(default=120.0, gt=0.0)
    window_after_seconds: float = Field(default=120.0, gt=0.0)
    step_seconds: float = Field(default=1.0, gt=0.0)


class SimulationArchivedDemoRequest(BaseModel):
    mode: SimulationMode = SimulationMode.PREDICTED_CLOSE_APPROACH
    window_before_seconds: float = Field(default=120.0, gt=0.0)
    window_after_seconds: float = Field(default=120.0, gt=0.0)
    step_seconds: float = Field(default=1.0, gt=0.0)


class SimulationCapabilitiesResponse(BaseModel):
    max_half_window_seconds: float
    min_step_seconds: float
    max_step_seconds: float
    default_window_before_seconds: float
    default_window_after_seconds: float
    default_step_seconds: float
    max_samples_per_scenario: int
    max_scenarios: int
    scenario_ttl_seconds: int
    archived_demo_available: bool
    archived_demo_label: str
    supported_modes: List[SimulationMode]
    supported_frames: List[SimulationFrame]


class SimulationDeleteResponse(BaseModel):
    scenario_id: str
    deleted: bool


class SecondaryScreeningStatus(str, Enum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    NOT_PERFORMED = "not_performed"
    UNAVAILABLE = "unavailable"


class SimulationAvoidanceRequest(BaseModel):
    target_role: SimulationObjectRole = SimulationObjectRole.PRIMARY
    lead_time_seconds: float = Field(default=1800.0, ge=60.0, le=14400.0)
    radial_m_s: float = Field(default=0.0, ge=-50.0, le=50.0)
    along_track_m_s: float = Field(default=1.0, ge=-50.0, le=50.0)
    cross_track_m_s: float = Field(default=0.0, ge=-50.0, le=50.0)


class SimulationAvoidanceSample(BaseModel):
    t_utc: datetime
    t_rel_tca_seconds: float
    adjusted_gcrs_km: Tuple[float, float, float]
    adjusted_local_km: Tuple[float, float, float]
    adjusted_itrf_km: Tuple[float, float, float]
    adjusted_separation_km: float
    original_separation_km: float
    post_burn: bool


class SimulationAvoidanceResponse(BaseModel):
    scenario_id: str
    target_role: SimulationObjectRole
    target_norad_cat_id: int
    target_object_name: str
    maneuver_burn_utc: datetime
    maneuver_burn_t_rel_s: float
    delta_v_rtn_m_s: Tuple[float, float, float]
    delta_v_gcrs_m_s: Tuple[float, float, float]
    delta_v_magnitude_m_s: float
    dynamics_model: str
    original_miss_distance_km: float
    adjusted_miss_distance_km: float
    miss_distance_change_km: float
    original_tca_utc: datetime
    adjusted_tca_utc: datetime
    adjusted_tca_t_rel_s: float
    adjusted_minimum_at_window_boundary: bool
    secondary_screening_status: SecondaryScreeningStatus
    secondary_screening_note: str
    maneuver_authority_note: str
    limitations: List[str]
    samples: List[SimulationAvoidanceSample]


class ManeuverOutcomeClassification(str, Enum):
    IMPROVED = "improved"
    WORSENED = "worsened"
    NO_MEANINGFUL_CHANGE = "no_meaningful_change"


class SimulationManeuverComparison(BaseModel):
    original_miss_distance_km: float
    adjusted_miss_distance_km: float
    signed_separation_change_km: float
    separation_ratio: Optional[float] = None
    percentage_change: Optional[float] = None
    tca_shift_seconds: float
    total_delta_v_m_s: float
    outcome_classification: ManeuverOutcomeClassification
    meaningful_change_threshold_km: float = 0.0001
    secondary_screening_status: SecondaryScreeningStatus
    note: str


class SimulationEvidenceSnapshot(BaseModel):
    scenario_id: str
    scenario_version: str
    avoidance_version: str = "none"
    retrieved_at_utc: datetime
    mode: SimulationMode
    status: SimulationScenarioStatus
    source_type: SimulationSourceType
    source_label: str
    event_id: str
    dataset_id: Optional[str] = None
    job_id: Optional[str] = None
    created_at_utc: datetime
    expires_at_utc: datetime
    evaluation_reference_time_utc: datetime
    screening_completeness: str
    primary_object: SimulationObjectMetadata
    secondary_object: SimulationObjectMetadata
    original_tca_utc: datetime
    original_miss_distance_km: float
    original_relative_velocity_km_s: float
    original_risk_score: Optional[float] = None
    original_risk_classification: Optional[str] = None
    scientific_confidence: Optional[str] = None
    reference_frames: List[str] = Field(default_factory=lambda: ["GCRS", "ENCOUNTER_LOCAL", "ITRF"])
    hypothetical_assumption: Optional[HypotheticalCollisionAssumption] = None
    representative_fragment_seed: Optional[int] = None
    avoidance_available: bool = False
    avoidance_target_object: Optional[str] = None
    avoidance_burn_utc: Optional[datetime] = None
    avoidance_lead_time_seconds: Optional[float] = None
    avoidance_delta_v_rtn_m_s: Optional[Tuple[float, float, float]] = None
    avoidance_dynamics_model: Optional[str] = None
    maneuver_comparison: Optional[SimulationManeuverComparison] = None
    scientific_limitations: List[str] = Field(default_factory=list)


class SimulationReportCitation(BaseModel):
    title: str
    section_or_page: Optional[str] = None
    source_url: Optional[str] = None
    chunk_id: str


class SimulationReportResponse(BaseModel):
    report_id: str
    title: str
    generated_at_utc: datetime
    evidence_snapshot: SimulationEvidenceSnapshot
    executive_summary: str
    ai_interpretation: Optional[str] = None
    ai_interpretation_status: str = "not_requested"
    ai_evidence_version: Optional[str] = None
    citations: List[SimulationReportCitation] = Field(default_factory=list)
    disclosures_and_limitations: List[str] = Field(default_factory=list)
