"""
Pydantic models and internal batch container for orbital propagation (Step 2).

Coordinate frames and units
---------------------------
* Cartesian positions (`CartesianPosition`): GCRS (Geocentric Celestial
  Reference System) in kilometers (`km`).
* Cartesian velocities (`CartesianVelocity`): GCRS in kilometers per second
  (`km/s`), with scalar speed magnitude in `km/s`.
* Geographic positions (`GeographicPosition`): WGS84 reference ellipsoid
  (`latitude_deg`, `longitude_deg`, `altitude_km` above the ellipsoid).
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import numpy as np
from pydantic import BaseModel, Field

from app.models.satellite import DataFreshness, SatelliteCategory


class CartesianPosition(BaseModel):
    """Earth-centered GCRS position vector in kilometers."""
    x_km: float = Field(..., description="GCRS X coordinate (km)")
    y_km: float = Field(..., description="GCRS Y coordinate (km)")
    z_km: float = Field(..., description="GCRS Z coordinate (km)")


class CartesianVelocity(BaseModel):
    """Earth-centered GCRS velocity vector and speed in km/s."""
    vx_km_s: float = Field(..., description="GCRS X velocity (km/s)")
    vy_km_s: float = Field(..., description="GCRS Y velocity (km/s)")
    vz_km_s: float = Field(..., description="GCRS Z velocity (km/s)")
    speed_km_s: float = Field(..., ge=0.0, description="Velocity magnitude (km/s)")


class GeographicPosition(BaseModel):
    """Sub-satellite point on the WGS84 reference ellipsoid."""
    latitude_deg: float = Field(..., ge=-90.0, le=90.0, description="Geodetic latitude (degrees)")
    longitude_deg: float = Field(..., ge=-180.0, le=180.0, description="Geodetic longitude (degrees)")
    altitude_km: float = Field(..., description="Height above WGS84 ellipsoid (km)")


class PropagationWarning(BaseModel):
    """Structured warning for a failed object or sample propagation."""
    norad_cat_id: Optional[int] = Field(None, description="NORAD catalog ID if applicable")
    object_name: Optional[str] = Field(None, description="Object name if applicable")
    timestamp_utc: Optional[datetime] = Field(None, description="UTC timestamp of failure if applicable")
    reason: str = Field(..., description="Concise failure or warning reason")


class OrbitalPosition(BaseModel):
    """Estimated orbital state of a tracked object at a single UTC timestamp."""
    object_name: str
    norad_cat_id: int
    category: SatelliteCategory
    source_category: str

    calculation_timestamp_utc: datetime
    orbital_epoch: Optional[str] = Field(None, description="Epoch of orbital elements from provider")
    retrieved_at: datetime = Field(..., description="UTC timestamp when orbital elements were downloaded")
    orbital_element_age_seconds: Optional[float] = Field(
        None,
        description="Signed difference (calculation_timestamp - orbital_epoch) in seconds",
    )
    freshness: DataFreshness

    position: CartesianPosition
    velocity: CartesianVelocity
    geographic: GeographicPosition


class OrbitPositionsResponse(BaseModel):
    """Response for GET /api/orbits/positions."""
    calculation_timestamp_utc: datetime
    coordinate_frame: str = "GCRS"
    geographic_datum: str = "WGS84"
    propagation_model: str = "SGP4 (Skyfield)"

    total_available: int
    selected_count: int
    successful_count: int
    failed_count: int

    positions: List[OrbitalPosition]
    cache_status: DataFreshness
    data_source_status: str = "unknown"
    offline_mode: bool = False
    reference_time_mode: str = "realtime"
    warnings: List[str] = Field(default_factory=list)
    propagation_failures: List[PropagationWarning] = Field(default_factory=list)


class SingleOrbitPositionResponse(BaseModel):
    """Response for GET /api/orbits/{norad_id}/position."""
    object_name: str
    norad_cat_id: int
    category: SatelliteCategory
    source_category: str

    calculation_timestamp_utc: datetime
    orbital_epoch: Optional[str] = None
    retrieved_at: datetime
    orbital_element_age_seconds: Optional[float] = None
    freshness: DataFreshness

    coordinate_frame: str = "GCRS"
    geographic_datum: str = "WGS84"
    propagation_model: str = "SGP4 (Skyfield)"

    position: CartesianPosition
    velocity: CartesianVelocity
    geographic: GeographicPosition
    data_source_status: str = "unknown"
    offline_mode: bool = False
    reference_time_mode: str = "realtime"
    warnings: List[str] = Field(default_factory=list)


class TrajectorySample(BaseModel):
    """Single chronological sample in a predicted trajectory."""
    timestamp_utc: datetime
    position: CartesianPosition
    velocity: CartesianVelocity
    geographic: GeographicPosition


class FailedTrajectorySample(BaseModel):
    """Details for a trajectory timestamp that failed propagation or validation."""
    timestamp_utc: datetime
    reason: str


class OrbitPredictionResponse(BaseModel):
    """Response for GET /api/orbits/{norad_id}/trajectory."""
    object_name: str
    norad_cat_id: int
    category: SatelliteCategory
    source_category: str

    start_time_utc: datetime
    end_time_utc: datetime
    duration_hours: float
    step_seconds: int

    requested_samples: int
    successful_samples: int
    failed_samples: int

    coordinate_frame: str = "GCRS"
    geographic_datum: str = "WGS84"
    propagation_model: str = "SGP4 (Skyfield)"

    orbital_epoch: Optional[str] = None
    retrieved_at: datetime
    orbital_element_age_seconds: Optional[float] = None
    freshness: DataFreshness

    trajectory: List[TrajectorySample]
    failed_samples_detail: List[FailedTrajectorySample] = Field(default_factory=list)
    data_source_status: str = "unknown"
    offline_mode: bool = False
    reference_time_mode: str = "realtime"
    warnings: List[str] = Field(default_factory=list)


@dataclass
class BatchPropagationResult:
    """
    Internal NumPy-backed propagation result for Step 3 collision screening.

    Array shapes:
        positions_km:    (num_objects, num_timestamps, 3) float64 in GCRS km
        velocities_km_s: (num_objects, num_timestamps, 3) float64 in GCRS km/s
        validity_mask:   (num_objects, num_timestamps) bool
    Invalid samples contain ``np.nan`` in positions/velocities and ``False``
    in ``validity_mask``.
    """
    positions_km: np.ndarray
    velocities_km_s: np.ndarray
    validity_mask: np.ndarray
    norad_ids: List[int]
    object_names: List[str]
    categories: List[SatelliteCategory]
    timestamps_utc: List[datetime]
    orbital_epochs_utc: List[Optional[str]] = field(default_factory=list)
    retrieved_at_utc: List[datetime] = field(default_factory=list)
    cache_freshness: List[DataFreshness] = field(default_factory=list)
    orbital_element_age_start_seconds: List[Optional[float]] = field(default_factory=list)
    orbital_element_age_end_seconds: List[Optional[float]] = field(default_factory=list)
    max_abs_orbital_element_age_seconds: List[Optional[float]] = field(default_factory=list)
    reliability_warnings: List[List[str]] = field(default_factory=list)
    coordinate_frame: str = "GCRS"
    propagation_model: str = "SGP4 (Skyfield)"
    warnings: List[PropagationWarning] = field(default_factory=list)
    total_failed_objects: int = 0
    total_failed_samples: int = 0
