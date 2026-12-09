"""
FastAPI router for the Collision Simulation Laboratory (Step 7).
"""

import asyncio
import re
from functools import partial
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Query, Response

from app.models.simulation import (
    SimulationArchivedDemoRequest,
    SimulationAvoidanceRequest,
    SimulationAvoidanceResponse,
    SimulationCapabilitiesResponse,
    SimulationDeleteResponse,
    SimulationEvidenceSnapshot,
    SimulationFrame,
    SimulationFromConjunctionRequest,
    SimulationReportResponse,
    SimulationScenarioMetadata,
    SimulationTrajectoryResponse,
)
from app.services import simulation_ai_service, simulation_report_service, simulation_service
from app.services.simulation_service import (
    SimulationAccessDeniedError,
    SimulationExpiredError,
    SimulationNotFoundError,
    SimulationOverloadError,
    SimulationUnavailableError,
    SimulationValidationError,
)

router = APIRouter(prefix="/api/simulations", tags=["simulations"])


def _handle_simulation_error(exc: Exception) -> HTTPException:
    if isinstance(exc, simulation_ai_service.SimulationVersionConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, SimulationValidationError):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, SimulationNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, SimulationExpiredError):
        return HTTPException(status_code=410, detail=str(exc))
    if isinstance(exc, SimulationAccessDeniedError):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, SimulationOverloadError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, SimulationUnavailableError):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


@router.get("/capabilities", response_model=SimulationCapabilitiesResponse)
async def get_simulation_capabilities() -> SimulationCapabilitiesResponse:
    return simulation_service.get_capabilities()


@router.post("/from-conjunction", response_model=SimulationScenarioMetadata)
async def create_simulation_from_conjunction(
    request: SimulationFromConjunctionRequest,
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> SimulationScenarioMetadata:
    loop = asyncio.get_running_loop()
    executor = simulation_service.ensure_simulation_executor()
    try:
        return await loop.run_in_executor(
            executor,
            partial(
                simulation_service.create_scenario_from_conjunction,
                request,
                session_id=x_kessler_session_id,
            ),
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc


@router.post("/archived-demo", response_model=SimulationScenarioMetadata)
async def create_archived_demo_simulation(
    request: SimulationArchivedDemoRequest,
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> SimulationScenarioMetadata:
    loop = asyncio.get_running_loop()
    executor = simulation_service.ensure_simulation_executor()
    try:
        return await loop.run_in_executor(
            executor,
            partial(
                simulation_service.create_archived_demo_scenario,
                request,
                session_id=x_kessler_session_id,
            ),
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc


@router.get("/{scenario_id}", response_model=SimulationScenarioMetadata)
async def get_simulation_scenario(
    scenario_id: str,
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> SimulationScenarioMetadata:
    try:
        return simulation_service.get_scenario_metadata(
            scenario_id,
            session_id=x_kessler_session_id,
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc


@router.get("/{scenario_id}/trajectory", response_model=SimulationTrajectoryResponse)
async def get_simulation_trajectory(
    scenario_id: str,
    frame: SimulationFrame = Query(default=SimulationFrame.GCRS),
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> SimulationTrajectoryResponse:
    try:
        return simulation_service.get_scenario_trajectory(
            scenario_id,
            frame=frame,
            session_id=x_kessler_session_id,
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc


@router.delete("/{scenario_id}", response_model=SimulationDeleteResponse)
async def delete_simulation_scenario(
    scenario_id: str,
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> SimulationDeleteResponse:
    try:
        return simulation_service.delete_scenario(
            scenario_id,
            session_id=x_kessler_session_id,
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc


@router.post("/{scenario_id}/avoidance", response_model=SimulationAvoidanceResponse)
async def compute_simulation_avoidance(
    scenario_id: str,
    request: SimulationAvoidanceRequest,
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> SimulationAvoidanceResponse:
    loop = asyncio.get_running_loop()
    executor = simulation_service.ensure_simulation_executor()
    try:
        return await loop.run_in_executor(
            executor,
            partial(
                simulation_service.compute_avoidance_for_scenario,
                scenario_id,
                request,
                session_id=x_kessler_session_id,
            ),
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc


@router.delete("/{scenario_id}/avoidance", response_model=SimulationDeleteResponse)
async def clear_simulation_avoidance(
    scenario_id: str,
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> SimulationDeleteResponse:
    try:
        return simulation_service.clear_avoidance_for_scenario(
            scenario_id,
            session_id=x_kessler_session_id,
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc


@router.get("/{scenario_id}/context", response_model=SimulationEvidenceSnapshot)
async def get_simulation_context_snapshot(
    scenario_id: str,
    expected_scenario_version: Optional[str] = Query(default=None),
    expected_avoidance_version: Optional[str] = Query(default=None),
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> SimulationEvidenceSnapshot:
    try:
        return simulation_ai_service.build_simulation_evidence_snapshot(
            scenario_id,
            session_id=x_kessler_session_id,
            expected_scenario_version=expected_scenario_version,
            expected_avoidance_version=expected_avoidance_version,
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc


@router.get("/{scenario_id}/report", response_model=SimulationReportResponse)
async def get_simulation_report(
    scenario_id: str,
    ai_interpretation: Optional[str] = Query(default=None, max_length=4000),
    ai_evidence_version: Optional[str] = Query(default=None, max_length=64),
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> SimulationReportResponse:
    try:
        return simulation_report_service.build_simulation_report(
            scenario_id,
            session_id=x_kessler_session_id,
            ai_interpretation=ai_interpretation,
            ai_evidence_version=ai_evidence_version,
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc


@router.get("/{scenario_id}/report.pdf")
async def download_simulation_report_pdf(
    scenario_id: str,
    ai_interpretation: Optional[str] = Query(default=None, max_length=4000),
    ai_evidence_version: Optional[str] = Query(default=None, max_length=64),
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> Response:
    try:
        report = simulation_report_service.build_simulation_report(
            scenario_id,
            session_id=x_kessler_session_id,
            ai_interpretation=ai_interpretation,
            ai_evidence_version=ai_evidence_version,
        )
        pdf_bytes = simulation_report_service.render_simulation_report_pdf_bytes(report)
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", scenario_id)[:48]
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="kessler-simulation-{safe_id}.pdf"',
                "Cache-Control": "no-store",
            },
        )
    except Exception as exc:
        raise _handle_simulation_error(exc) from exc
