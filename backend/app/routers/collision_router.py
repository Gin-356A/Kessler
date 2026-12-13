from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Query, Response

from app.config import (
    COLLISION_BG_MAX_HORIZON_HOURS,
    COLLISION_DEFAULT_HORIZON_HOURS,
    COLLISION_DEFAULT_LIMIT,
    COLLISION_DEFAULT_STEP_SECONDS,
    COLLISION_DEFAULT_THRESHOLD_KM,
    COLLISION_MAX_CANDIDATE_INTERVALS,
    COLLISION_MAX_COARSE_PAIR_INTERVALS,
    COLLISION_MAX_HORIZON_HOURS,
    COLLISION_MAX_LIMIT,
    COLLISION_MAX_OBJECTS,
    COLLISION_MAX_PAIRS,
    COLLISION_MAX_REFINEMENT_EVALS_PER_SCREENING,
    COLLISION_MAX_STEP_SECONDS,
    COLLISION_MAX_THRESHOLD_KM,
    COLLISION_MIN_STEP_SECONDS,
    COLLISION_MIN_THRESHOLD_KM,
)
from app.models.collision import (
    CollisionCapabilitiesResponse,
    CollisionJobStatusResponse,
    CollisionJobSubmitRequest,
    CollisionScreenResponse,
    LatestCollisionSummaryResponse,
    ScreeningMode,
)
from app.services import collision_job_service, collision_service
from app.services.collision_job_service import (
    JobAccessDeniedError,
    JobExpiredError,
    JobNotReadyError,
    JobTerminalError,
)
from app.services.collision_service import ScreeningOverloadError
from app.services.orbit_service import (
    InvalidParametersError,
    ProviderUnavailableError,
    SatelliteNotFoundError,
)

router = APIRouter(prefix="/api/collisions", tags=["Collisions"])


def _handle_collision_error(exc: Exception) -> None:
    if isinstance(exc, InvalidParametersError):
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if isinstance(exc, SatelliteNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, ProviderUnavailableError):
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if isinstance(exc, MemoryError):
        raise HTTPException(status_code=503, detail="Allocation failed. Free RAM or narrow the catalog.") from exc
    if isinstance(exc, ScreeningOverloadError):
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": "5"},
        ) from exc
    raise exc


@router.get(
    "/summary",
    response_model=LatestCollisionSummaryResponse,
    summary="Latest completed collision screening summary",
    description="Returns the summary of the most recent completed collision screening without triggering a new screening run.",
)
def get_collision_summary():
    return collision_service.get_latest_summary()


@router.get(
    "/screen",
    response_model=CollisionScreenResponse,
    summary="Run conjunction screening",
    description=(
        "Screens eligible tracked object pairs for predicted close approaches over a future "
        "UTC window using SGP4 propagation, conservative broad-phase filtering, adaptive "
        "subdivision, and Golden-Section TCA refinement."
    ),
    responses={
        422: {"description": "Invalid screening parameters or workload limit exceeded"},
        429: {"description": "Screening capacity temporarily exhausted"},
        503: {"description": "Required orbital dataset is unavailable"},
    },
)
def screen_collisions(
    mode: ScreeningMode = Query(
        ScreeningMode.SATELLITES_VS_DEBRIS,
        description="Screening mode: satellites_vs_debris, satellites_vs_satellites, single_vs_all, or all_pairs",
    ),
    start_time: Optional[datetime] = Query(
        None,
        description="Timezone-aware UTC start timestamp (defaults to bucketed current UTC time or demo reference time)",
    ),
    horizon_hours: float = Query(
        COLLISION_DEFAULT_HORIZON_HOURS,
        gt=0,
        le=COLLISION_MAX_HORIZON_HOURS,
        description=f"Prediction horizon in hours (0 < horizon <= {COLLISION_MAX_HORIZON_HOURS})",
    ),
    coarse_step_seconds: int = Query(
        COLLISION_DEFAULT_STEP_SECONDS,
        ge=COLLISION_MIN_STEP_SECONDS,
        le=COLLISION_MAX_STEP_SECONDS,
        description=f"Coarse sampling interval in seconds ({COLLISION_MIN_STEP_SECONDS}–{COLLISION_MAX_STEP_SECONDS})",
    ),
    threshold_km: float = Query(
        COLLISION_DEFAULT_THRESHOLD_KM,
        ge=COLLISION_MIN_THRESHOLD_KM,
        le=COLLISION_MAX_THRESHOLD_KM,
        description=f"Conjunction reporting threshold in km ({COLLISION_MIN_THRESHOLD_KM}–{COLLISION_MAX_THRESHOLD_KM})",
    ),
    target_norad_id: Optional[int] = Query(
        None,
        ge=1,
        description="Target NORAD catalog ID (required only for single_vs_all mode)",
    ),
    category: Optional[str] = Query(
        None,
        description="Optional category filter: iss, starlink, or debris",
    ),
    limit: int = Query(
        COLLISION_DEFAULT_LIMIT,
        ge=1,
        le=COLLISION_MAX_LIMIT,
        description=f"Maximum conjunction events to return (1–{COLLISION_MAX_LIMIT})",
    ),
):
    try:
        return collision_service.screen_collisions(
            mode=mode,
            start_time=start_time,
            horizon_hours=horizon_hours,
            step_seconds=coarse_step_seconds,
            threshold_km=threshold_km,
            target_norad_id=target_norad_id,
            category_filter=category,
            limit=limit,
        )
    except Exception as exc:
        _handle_collision_error(exc)


@router.get(
    "/satellite/{norad_id}",
    response_model=CollisionScreenResponse,
    summary="Screen a single satellite against eligible objects",
    description="Screens a specific NORAD catalog ID against all other eligible tracked objects.",
    responses={
        404: {"description": "Target satellite not found in tracked dataset"},
        422: {"description": "Invalid parameters or workload limit exceeded"},
        429: {"description": "Screening capacity temporarily exhausted"},
        503: {"description": "Required orbital dataset is unavailable"},
    },
)
def screen_single_satellite(
    norad_id: int,
    start_time: Optional[datetime] = Query(
        None,
        description="Timezone-aware UTC start timestamp",
    ),
    horizon_hours: float = Query(
        COLLISION_DEFAULT_HORIZON_HOURS,
        gt=0,
        le=COLLISION_MAX_HORIZON_HOURS,
        description=f"Prediction horizon in hours (0 < horizon <= {COLLISION_MAX_HORIZON_HOURS})",
    ),
    coarse_step_seconds: int = Query(
        COLLISION_DEFAULT_STEP_SECONDS,
        ge=COLLISION_MIN_STEP_SECONDS,
        le=COLLISION_MAX_STEP_SECONDS,
        description=f"Coarse sampling interval in seconds ({COLLISION_MIN_STEP_SECONDS}–{COLLISION_MAX_STEP_SECONDS})",
    ),
    threshold_km: float = Query(
        COLLISION_DEFAULT_THRESHOLD_KM,
        ge=COLLISION_MIN_THRESHOLD_KM,
        le=COLLISION_MAX_THRESHOLD_KM,
        description=f"Conjunction reporting threshold in km ({COLLISION_MIN_THRESHOLD_KM}–{COLLISION_MAX_THRESHOLD_KM})",
    ),
    category: Optional[str] = Query(
        None,
        description="Optional partner category filter: iss, starlink, or debris",
    ),
    limit: int = Query(
        COLLISION_DEFAULT_LIMIT,
        ge=1,
        le=COLLISION_MAX_LIMIT,
        description=f"Maximum conjunction events to return (1–{COLLISION_MAX_LIMIT})",
    ),
):
    try:
        return collision_service.screen_collisions(
            mode=ScreeningMode.SINGLE_VS_ALL,
            start_time=start_time,
            horizon_hours=horizon_hours,
            step_seconds=coarse_step_seconds,
            threshold_km=threshold_km,
            target_norad_id=norad_id,
            category_filter=category,
            limit=limit,
        )
    except Exception as exc:
        _handle_collision_error(exc)


def _handle_job_error(exc: Exception) -> None:
    if isinstance(exc, KeyError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, JobExpiredError):
        raise HTTPException(status_code=410, detail=str(exc)) from exc
    if isinstance(exc, JobAccessDeniedError):
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if isinstance(exc, JobNotReadyError):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, JobTerminalError):
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}) from exc
    _handle_collision_error(exc)


@router.get(
    "/capabilities",
    response_model=CollisionCapabilitiesResponse,
    summary="Get active collision screening horizon and workload capabilities",
)
def get_collision_capabilities():
    return CollisionCapabilitiesResponse(
        sync_max_horizon_hours=float(COLLISION_MAX_HORIZON_HOURS),
        bg_max_horizon_hours=float(COLLISION_BG_MAX_HORIZON_HOURS),
        max_objects=COLLISION_MAX_OBJECTS,
        max_pairs=COLLISION_MAX_PAIRS,
        max_coarse_pair_intervals=COLLISION_MAX_COARSE_PAIR_INTERVALS,
        max_candidate_intervals=COLLISION_MAX_CANDIDATE_INTERVALS,
        max_refinement_evals=COLLISION_MAX_REFINEMENT_EVALS_PER_SCREENING,
        max_limit=COLLISION_MAX_LIMIT,
        supported_steps_seconds=[30, 60, 120],
    )


@router.post(
    "/jobs",
    response_model=CollisionJobStatusResponse,
    summary="Submit a background collision screening job",
    responses={
        200: {"description": "Reused an existing eligible completed screening result"},
        202: {"description": "Screening job accepted into queue or running"},
        422: {"description": "Invalid screening parameters or workload limit exceeded"},
        429: {"description": "Queue or execution capacity exhausted"},
        503: {"description": "Required orbital dataset is unavailable"},
    },
)
def submit_collision_job(
    payload: CollisionJobSubmitRequest,
    response: Response,
    x_kessler_session_id: Optional[str] = Header(None, alias="X-Kessler-Session-Id"),
):
    try:
        effective_req = (
            payload.model_copy(update={"session_id": x_kessler_session_id})
            if payload.session_id is None and x_kessler_session_id is not None
            else payload
        )
        status_resp, http_code = collision_job_service.get_job_manager().submit_job(effective_req)
        response.status_code = http_code
        return status_resp
    except Exception as exc:
        _handle_job_error(exc)


@router.get(
    "/jobs/{job_id}",
    response_model=CollisionJobStatusResponse,
    summary="Get background collision screening job status and progress",
)
def get_collision_job_status(
    job_id: str,
    x_kessler_session_id: Optional[str] = Header(None, alias="X-Kessler-Session-Id"),
):
    try:
        return collision_job_service.get_job_manager().get_status(job_id, session_id=x_kessler_session_id)
    except Exception as exc:
        _handle_job_error(exc)


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=CollisionJobStatusResponse,
    summary="Request cooperative cancellation of a background collision screening job",
)
def cancel_collision_job(
    job_id: str,
    x_kessler_session_id: Optional[str] = Header(None, alias="X-Kessler-Session-Id"),
):
    try:
        return collision_job_service.get_job_manager().cancel_job(job_id, session_id=x_kessler_session_id)
    except Exception as exc:
        _handle_job_error(exc)


@router.get(
    "/jobs/{job_id}/result",
    response_model=CollisionScreenResponse,
    summary="Retrieve completed background collision screening result",
)
def get_collision_job_result(
    job_id: str,
    x_kessler_session_id: Optional[str] = Header(None, alias="X-Kessler-Session-Id"),
    page: int = 0,
):
    try:
        return collision_job_service.get_job_manager().get_result(job_id, session_id=x_kessler_session_id, page=page)
    except Exception as exc:
        _handle_job_error(exc)
