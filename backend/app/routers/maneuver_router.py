from datetime import datetime, timezone
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException

from app.models.maneuver import ManeuverSimulationResult
from app.models.optimization import OptimizationRequest
from app.models.secondary_screening import (
    FinalManeuverAssessmentRequest,
    FinalManeuverAssessmentResponse,
    PublicManeuverOptimizeRequest,
    PublicManeuverOptimizeResponse,
    PublicManeuverSimulateRequest,
    PublicResultEnvelope,
    SecondaryScreeningRequest,
    SecondaryScreeningResult,
)
from app.services import orbit_service, collision_service, maneuver_service, secondary_screening_service
from app.services.collision_service import ScreeningOverloadError
from app.services.maneuver_service import ManeuverOverloadError
from app.services.orbit_service import (
    InvalidParametersError,
    PropagationFailedError,
    ProviderUnavailableError,
    SatelliteNotFoundError,
)

router = APIRouter(prefix="/api/maneuvers", tags=["Maneuvers"])


_manual_search = Lock()


def _reference(request):
    demo = orbit_service.KESSLER_DEMO_REFERENCE_TIME
    if demo is not None:
        return orbit_service.normalize_utc_timestamp(request.evaluation_reference_time_utc or demo)
    now = datetime.now(timezone.utc)
    return max(now, orbit_service.normalize_utc_timestamp(request.evaluation_reference_time_utc or now))


def _exclusive_search():
    if not _manual_search.acquire(blocking=False):
        raise HTTPException(429, "Manual optimization already running.", headers={"Retry-After": "5"})
    try:
        yield
    finally:
        _manual_search.release()


def _handle_maneuver_error(exc: Exception) -> None:
    if isinstance(exc, InvalidParametersError):
        msg = str(exc).lower()
        if "expired" in msg or "released" in msg or "evicted" in msg:
            raise HTTPException(status_code=410, detail=str(exc)) from exc
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if isinstance(exc, SatelliteNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, (ProviderUnavailableError, PropagationFailedError)):
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if isinstance(exc, (ManeuverOverloadError, ScreeningOverloadError)):
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": "5"},
        ) from exc
    raise exc


@router.post(
    "/simulate",
    response_model=ManeuverSimulationResult,
    summary="Simulate a hypothetical impulsive maneuver",
    responses={
        404: {"description": "Trusted conjunction or target satellite not found"},
        422: {"description": "Invalid maneuver parameters"},
        429: {"description": "Maneuver simulation capacity temporarily exhausted"},
        503: {"description": "Orbital data or propagation unavailable"},
    },
)
def simulate_maneuver(request: PublicManeuverSimulateRequest):
    ctx = None
    handle = None
    try:
        conj, comp = collision_service.resolve_trusted_conjunction_by_id(request.conjunction_event_id, request.dataset_id)
        ctx, _ = maneuver_service.build_simulation_context(
            target_norad_id=request.target_norad_id,
            maneuver_time_utc=request.maneuver_time_utc,
            horizon_hours=request.horizon_hours,
            evaluation_reference_time_utc=_reference(request),
            dynamics_model=request.dynamics_model,
            conjunction=conj,
            conjunction_screening_completeness=comp,
        )
        res, handle = maneuver_service.simulate_impulsive_maneuver(
            ctx,
            request.delta_v,
            output_step_seconds=request.output_step_seconds,
        )
        return res
    except Exception as exc:
        _handle_maneuver_error(exc)
    finally:
        if handle is not None:
            handle.release()
        if ctx is not None:
            maneuver_service.release_simulation_context(ctx)


@router.post(
    "/optimize", dependencies=[Depends(_exclusive_search)],
    response_model=PublicManeuverOptimizeResponse,
    summary="Optimize hypothetical avoidance maneuvers for a trusted conjunction",
    responses={
        404: {"description": "Trusted conjunction or target satellite not found"},
        422: {"description": "Invalid optimization parameters"},
        429: {"description": "Maneuver optimization capacity temporarily exhausted"},
        503: {"description": "Orbital data unavailable"},
    },
)
def optimize_maneuver(request: PublicManeuverOptimizeRequest):
    try:
        conj, comp = collision_service.resolve_trusted_conjunction_by_id(request.conjunction_event_id, request.dataset_id)
        opt_req = OptimizationRequest(
            target_norad_id=request.target_norad_id,
            secondary_norad_id=request.secondary_norad_id,
            conjunction_event_id=conj.event_id,
            burn_window_start_utc=request.burn_window_start_utc,
            burn_window_end_utc=request.burn_window_end_utc,
            evaluation_horizon_hours=request.evaluation_horizon_hours,
            min_delta_v_m_s=request.min_delta_v_m_s,
            max_delta_v_m_s=request.max_delta_v_m_s,
            target_separation_km=request.target_separation_km,
            lead_time_seconds=request.lead_time_seconds,
            permitted_directions=request.permitted_directions,
            search_profile=request.search_profile,
            max_candidates=request.max_candidates,
            max_wall_clock_seconds=request.max_wall_clock_seconds,
        )
        return secondary_screening_service.run_public_optimization(
            conj,
            comp,
            opt_req,
            dynamics_model=request.dynamics_model,
            evaluation_reference_time_utc=_reference(request),
        )
    except Exception as exc:
        _handle_maneuver_error(exc)


@router.post(
    "/secondary-screen",
    response_model=SecondaryScreeningResult,
    summary="Run full-catalog secondary conjunction screening on a server-issued finalist reference",
    responses={
        404: {"description": "Finalist reference not found"},
        410: {"description": "Finalist reference expired or released"},
        422: {"description": "Invalid secondary screening request"},
        429: {"description": "Capacity temporarily exhausted"},
        503: {"description": "Bound catalog snapshot unavailable"},
    },
)
def secondary_screen(request: SecondaryScreeningRequest):
    try:
        res = secondary_screening_service.screen_finalist_secondary_conjunctions(request)
        secondary_screening_service.register_public_result(
            PublicResultEnvelope(
                result_id=res.screening_id,
                result_type="secondary_screening",
                expires_at_utc=res.expires_at_utc,
                dependent_reconstruction_ids=(request.finalist_ref_id,),
                secondary_screening_result=res,
            )
        )
        return res
    except Exception as exc:
        _handle_maneuver_error(exc)


@router.post(
    "/assess", dependencies=[Depends(_exclusive_search)],
    response_model=FinalManeuverAssessmentResponse,
    summary="Run combined risk, optimization, finalist reconstruction, and secondary screening assessment",
    responses={
        404: {"description": "Trusted conjunction not found"},
        422: {"description": "Invalid assessment request"},
        429: {"description": "Capacity temporarily exhausted"},
        503: {"description": "Orbital data unavailable"},
    },
)
def assess_maneuver(request: FinalManeuverAssessmentRequest):
    try:
        return secondary_screening_service.assess_maneuver_end_to_end(
            request,
            evaluation_reference_time_utc=_reference(request),
        )
    except Exception as exc:
        _handle_maneuver_error(exc)


@router.get(
    "/results/{result_id}",
    response_model=PublicResultEnvelope,
    summary="Retrieve a server-issued Step 4 assessment or optimization result",
    responses={
        404: {"description": "Result reference not found"},
        410: {"description": "Result reference expired or released"},
    },
)
def get_result(result_id: str):
    try:
        return secondary_screening_service.get_public_result(result_id)
    except Exception as exc:
        _handle_maneuver_error(exc)


@router.delete(
    "/results/{result_id}",
    summary="Release a server-issued Step 4 result reference",
)
def delete_result(result_id: str):
    existed = secondary_screening_service.release_public_result(result_id)
    return {"result_id": result_id, "released": existed, "existed": existed}
