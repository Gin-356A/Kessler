from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field

from app.models.orbit import CartesianPosition, CartesianVelocity
from app.models.satellite import DataFreshness, SatelliteCategory


class ScreeningMode(str, Enum):
    SATELLITES_VS_DEBRIS = "satellites_vs_debris"
    SATELLITES_VS_SATELLITES = "satellites_vs_satellites"
    SINGLE_VS_ALL = "single_vs_all"
    ALL_PAIRS = "all_pairs"


class ScreeningCompleteness(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


class ConjunctionObjectState(BaseModel):
    object_name: str
    norad_cat_id: int
    category: SatelliteCategory
    orbital_epoch_utc: Optional[str] = None
    retrieved_at_utc: datetime
    position_gcrs_km: CartesianPosition
    velocity_gcrs_km_s: CartesianVelocity
    orbital_element_age_at_tca_seconds: Optional[float] = None
    freshness: DataFreshness
    data_source_status: str


class ConjunctionEvent(BaseModel):
    event_id: str
    dataset_id: str
    tca_utc: datetime
    minimum_separation_km: float = Field(..., ge=0.0)
    relative_speed_km_s: float = Field(..., ge=0.0)
    relative_position_gcrs_km: CartesianPosition
    relative_velocity_gcrs_km_s: CartesianVelocity
    time_until_tca_seconds: float
    has_passed: bool
    refinement_status: str
    achieved_tolerance_seconds: Optional[float] = None
    is_boundary_constrained: bool = False
    object_a: ConjunctionObjectState
    object_b: ConjunctionObjectState
    warnings: List[str] = Field(default_factory=list)


class ScreeningSummary(BaseModel):
    screening_id: str
    dataset_id: str
    screening_mode: ScreeningMode
    start_time_utc: datetime
    end_time_utc: datetime
    generated_at_utc: datetime
    evaluation_reference_time_utc: datetime
    horizon_hours: float
    coarse_step_seconds: int
    threshold_km: float
    target_norad_id: Optional[int] = None
    category_filter: Optional[str] = None
    result_limit: int
    available_objects: int
    selected_objects: int
    filtered_out_objects: int
    eligible_pairs: int
    fully_screened_pairs: int
    partially_screened_pairs: int
    unprocessed_pairs: int = 0
    skipped_pairs: int
    failed_objects: int
    failed_propagation_samples: int
    candidate_intervals: int
    subdivided_intervals: int
    unresolved_intervals: int
    unexamined_intervals: int = 0
    refinement_failures: int
    total_events_detected: int
    retained_events: int = 0
    returned_events: int
    is_truncated: bool
    is_count_incomplete: bool = False
    served_from_cache: bool = False
    computation_time_ms: float
    coordinate_frame: str = "GCRS"
    propagation_model: str = "SGP4 (Skyfield)"
    data_source_status: str
    freshness: DataFreshness
    offline_mode: bool
    reference_time_mode: str
    completeness: ScreeningCompleteness
    warnings: List[str] = Field(default_factory=list)


class CollisionScreenResponse(BaseModel):
    summary: ScreeningSummary
    events: List[ConjunctionEvent]


class LatestCollisionSummaryResponse(BaseModel):
    has_completed_screening: bool
    is_based_on_older_dataset: bool = False
    message: str
    summary: Optional[ScreeningSummary] = None
