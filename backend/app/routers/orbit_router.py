"""
FastAPI router for orbital position and trajectory prediction endpoints (Step 2).

All routes are synchronous ``def`` handlers so FastAPI executes Skyfield/NumPy
calculations in its worker threadpool without blocking the async event loop.
"""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.config import (
    ORBIT_DEFAULT_DURATION_HOURS,
    ORBIT_DEFAULT_STEP_SECONDS,
    ORBIT_MAX_DURATION_HOURS,
    ORBIT_MAX_STEP_SECONDS,
    ORBIT_MIN_STEP_SECONDS,
    ORBIT_POSITIONS_DEFAULT_LIMIT,
    ORBIT_POSITIONS_MAX_LIMIT,
)
from app.models.orbit import (
    OrbitPredictionResponse,
    OrbitPositionsResponse,
    SingleOrbitPositionResponse,
)
from app.services import orbit_service
from app.services.orbit_service import (
    InvalidParametersError,
    PropagationFailedError,
    ProviderUnavailableError,
    SatelliteNotFoundError,
)

router = APIRouter(prefix="/api/orbits", tags=["Orbits"])


def _handle_orbit_error(exc: Exception) -> None:
    """Map domain exceptions to consistent HTTP status codes."""
    if isinstance(exc, InvalidParametersError):
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if isinstance(exc, SatelliteNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, ProviderUnavailableError):
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if isinstance(exc, PropagationFailedError):
        raise HTTPException(
            status_code=422,
            detail={"error": "propagation_failed", "message": str(exc)},
        ) from exc
    raise exc


@router.get(
    "/positions",
    response_model=OrbitPositionsResponse,
    summary="Current or specified-time orbital positions",
    description=(
        "Calculates estimated GCRS positions/velocities and WGS84 geographic "
        "coordinates for tracked satellites at a single shared UTC timestamp."
    ),
    responses={
        422: {"description": "Invalid query parameter or timestamp"},
        503: {"description": "Required orbital data provider is unavailable"},
    },
)
def get_orbit_positions(
    category: Optional[str] = Query(
        None,
        description="Filter by category: iss, starlink, or debris",
    ),
    limit: int = Query(
        ORBIT_POSITIONS_DEFAULT_LIMIT,
        ge=1,
        le=ORBIT_POSITIONS_MAX_LIMIT,
        description=f"Maximum number of objects to propagate (1–{ORBIT_POSITIONS_MAX_LIMIT})",
    ),
    at: Optional[datetime] = Query(
        None,
        description="Timezone-aware UTC calculation timestamp (defaults to current UTC time)",
    ),
):
    try:
        return orbit_service.calculate_positions(
            category=category,
            limit=limit,
            at=at,
        )
    except Exception as exc:
        _handle_orbit_error(exc)


@router.get(
    "/{norad_id}/position",
    response_model=SingleOrbitPositionResponse,
    summary="Single satellite orbital position",
    description=(
        "Calculates estimated GCRS Cartesian position/velocity and WGS84 "
        "geographic coordinates for a specific NORAD catalog ID."
    ),
    responses={
        404: {"description": "Satellite not found in tracked dataset"},
        422: {"description": "Invalid timestamp or propagation failure"},
        503: {"description": "Required orbital data provider is unavailable"},
    },
)
def get_single_orbit_position(
    norad_id: int,
    at: Optional[datetime] = Query(
        None,
        description="Timezone-aware UTC calculation timestamp (defaults to current UTC time)",
    ),
):
    try:
        return orbit_service.calculate_single_position(norad_id=norad_id, at=at)
    except Exception as exc:
        _handle_orbit_error(exc)


@router.get(
    "/{norad_id}/trajectory",
    response_model=OrbitPredictionResponse,
    summary="Future orbital trajectory prediction",
    description=(
        "Predicts future GCRS and WGS84 orbital states for a specific NORAD "
        "catalog ID using Skyfield's vectorized SGP4 propagator."
    ),
    responses={
        404: {"description": "Satellite not found in tracked dataset"},
        422: {"description": "Invalid prediction parameters, sample budget exceeded, or propagation failure"},
        503: {"description": "Required orbital data provider is unavailable"},
    },
)
def get_orbit_trajectory(
    norad_id: int,
    start_time: Optional[datetime] = Query(
        None,
        description="Timezone-aware UTC start timestamp (defaults to current UTC time)",
    ),
    duration_hours: float = Query(
        ORBIT_DEFAULT_DURATION_HOURS,
        gt=0,
        le=ORBIT_MAX_DURATION_HOURS,
        description=f"Prediction duration in hours (0 < duration <= {ORBIT_MAX_DURATION_HOURS})",
    ),
    step_seconds: int = Query(
        ORBIT_DEFAULT_STEP_SECONDS,
        ge=ORBIT_MIN_STEP_SECONDS,
        le=ORBIT_MAX_STEP_SECONDS,
        description=f"Sampling interval in seconds ({ORBIT_MIN_STEP_SECONDS}–{ORBIT_MAX_STEP_SECONDS})",
    ),
):
    try:
        return orbit_service.predict_trajectory(
            norad_id=norad_id,
            start_time=start_time,
            duration_hours=duration_hours,
            step_seconds=step_seconds,
        )
    except Exception as exc:
        _handle_orbit_error(exc)
