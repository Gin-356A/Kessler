from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.models.decision_support import (
    DecisionOutcomeStatus,
    DecisionSupportRequest,
    DecisionSupportResponse,
    SessionContextState,
)
from app.models.llm import AIErrorCode, AIServiceDiagnostics
from app.services import decision_support_service, llm_service, session_context_service

router = APIRouter(prefix="/api/ai", tags=["AI Flight Director"])


class AIStatusResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    llm: AIServiceDiagnostics
    active_sessions: int = Field(0, ge=0)
    estimated_session_memory_bytes: int = Field(0, ge=0)
    session_store_initialized: bool = False


class SessionCreateResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    context_version: int
    created_at_utc: datetime
    expires_at_utc: datetime
    security_note: str = (
        "Session identifiers isolate local conversation context only and do not provide authenticated user identity."
    )


class SessionResetRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_context_version: Optional[int] = Field(None, ge=1)


class SessionDeleteResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    deleted: bool
    session_id: str


@router.get("/status", response_model=AIStatusResponse)
async def get_ai_status(probe_provider: bool = False) -> AIStatusResponse:
    diag = await llm_service.get_llm_diagnostics(probe_provider=probe_provider)
    stats = session_context_service.get_session_stats()
    return AIStatusResponse(
        llm=diag,
        active_sessions=stats["active_sessions"],
        estimated_session_memory_bytes=stats["estimated_memory_bytes"],
        session_store_initialized=bool(stats["initialized"]),
    )


@router.post("/sessions", response_model=SessionCreateResponse, status_code=201)
def create_ai_session() -> SessionCreateResponse:
    state, _ = session_context_service.create_or_load_session(session_id=None)
    return SessionCreateResponse(
        session_id=state.session_id,
        context_version=state.context_version,
        created_at_utc=state.created_at_utc,
        expires_at_utc=state.expires_at_utc,
    )


@router.get("/sessions/{session_id}", response_model=SessionContextState)
def get_ai_session(session_id: str) -> SessionContextState:
    try:
        return session_context_service.get_session_snapshot(session_id)
    except session_context_service.SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/reset", response_model=SessionContextState)
def reset_ai_session(
    session_id: str,
    body: Optional[SessionResetRequest] = None,
) -> SessionContextState:
    try:
        exp_v = body.expected_context_version if body is not None else None
        return session_context_service.reset_session(session_id, expected_version=exp_v)
    except session_context_service.SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except session_context_service.SessionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
def delete_ai_session(session_id: str) -> SessionDeleteResponse:
    try:
        deleted = session_context_service.delete_session(session_id)
        return SessionDeleteResponse(deleted=deleted, session_id=session_id)
    except session_context_service.SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/chat", response_model=DecisionSupportResponse)
async def ai_chat(
    request: DecisionSupportRequest,
    x_kessler_session_id: Optional[str] = Header(default=None, alias="X-Kessler-Session-Id"),
) -> DecisionSupportResponse:
    if request.simulation_scenario_id and not request.simulation_session_id and x_kessler_session_id:
        request = request.model_copy(update={"simulation_session_id": x_kessler_session_id})
    resp = await decision_support_service.handle_decision_support(request)
    if resp.outcome_status == DecisionOutcomeStatus.REJECTED_GENERATION and resp.error is not None:
        raise HTTPException(status_code=403, detail=resp.error.message)
    if resp.error is not None:
        code = resp.error.code
        if resp.clarification is not None and resp.clarification.reason_code == "SESSION_NOT_FOUND":
            raise HTTPException(status_code=404, detail=resp.error.message)
        if code == AIErrorCode.CONTEXT_STALE:
            raise HTTPException(status_code=409, detail=resp.error.message)
        if code in (AIErrorCode.INFERENCE_SATURATION, AIErrorCode.RATE_LIMITED, AIErrorCode.RETRIEVAL_OVERLOADED):
            if (code == AIErrorCode.INFERENCE_SATURATION
                    and resp.outcome_status == DecisionOutcomeStatus.PARTIAL_RESULTS
                    and resp.authoritative_facts):
                return resp.model_copy(update={
                    "direct_answer": "Model capacity unavailable. Showing verified calculations only. " + resp.direct_answer
                })
            raise HTTPException(status_code=429, detail=resp.error.message)
        if code == AIErrorCode.SERVICE_SHUTTING_DOWN:
            raise HTTPException(status_code=503, detail=resp.error.message)
    if resp.outcome_status == DecisionOutcomeStatus.TIMED_OUT:
        raise HTTPException(status_code=504, detail=resp.direct_answer)
    return resp
