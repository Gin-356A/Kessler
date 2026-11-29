import time
from fastapi import APIRouter, HTTPException

from app.models.collision import ScreeningCompleteness
from app.models.risk import BatchRiskAssessmentResponse, BatchRiskAssessmentSummary, DataConfidenceLevel, RiskLevel
from app.models.secondary_screening import PublicRiskAssessRequest
from app.services import collision_service, risk_service
from app.services.orbit_service import InvalidParametersError, ProviderUnavailableError, SatelliteNotFoundError

router = APIRouter(prefix="/api/risk", tags=["Risk"])


@router.post(
    "/assess",
    response_model=BatchRiskAssessmentResponse,
    summary="Assess conjunction risk from trusted screening event IDs",
    responses={
        404: {"description": "Trusted conjunction event not found or evicted"},
        422: {"description": "Invalid risk assessment request"},
        503: {"description": "Required orbital data unavailable"},
    },
)
def assess_risk(request: PublicRiskAssessRequest):
    try:
        t0 = time.perf_counter()
        seen_ids = set()
        assessments = []
        comps = set()
        for eid in request.conjunction_event_ids:
            if eid in seen_ids:
                raise InvalidParametersError(f"Duplicate conjunction event_id '{eid}' in batch.")
            seen_ids.add(eid)
            ev, comp = collision_service.resolve_trusted_conjunction_by_id(eid)
            comps.add(comp)
            assessments.append(
                risk_service.assess_conjunction(
                    ev,
                    screening_completeness=comp,
                    reference_time=request.reference_time_utc,
                )
            )
        assessments.sort(
            key=lambda a: (
                a.is_past_conjunction,
                -a.risk_score,
                a.minimum_separation_km,
                a.tca_utc,
                a.object_a_norad_id,
                a.object_b_norad_id,
                a.event_id,
            )
        )
        counts_risk = {lvl.value: 0 for lvl in RiskLevel}
        counts_conf = {lvl.value: 0 for lvl in DataConfidenceLevel}
        upcoming_cnt = 0
        past_cnt = 0
        hi_up_id = None
        hi_up_score = None
        hi_id = None
        hi_score = None
        for a in assessments:
            counts_risk[a.risk_classification.value] += 1
            counts_conf[a.data_confidence.confidence_level.value] += 1
            if a.is_past_conjunction:
                past_cnt += 1
            else:
                upcoming_cnt += 1
                if hi_up_score is None or a.risk_score > hi_up_score:
                    hi_up_score = a.risk_score
                    hi_up_id = a.event_id
            if hi_score is None or a.risk_score > hi_score:
                hi_score = a.risk_score
                hi_id = a.event_id

        overall_comp = (
            ScreeningCompleteness.FAILED
            if ScreeningCompleteness.FAILED in comps
            else (
                ScreeningCompleteness.PARTIAL
                if ScreeningCompleteness.PARTIAL in comps or len(comps) > 1
                else (next(iter(comps)) if comps else None)
            )
        )
        summary = BatchRiskAssessmentSummary(
            total_assessed=len(assessments),
            counts_by_risk_level=counts_risk,
            counts_by_confidence_level=counts_conf,
            upcoming_conjunctions_count=upcoming_cnt,
            past_conjunctions_count=past_cnt,
            highest_upcoming_risk_event_id=hi_up_id,
            highest_upcoming_risk_score=hi_up_score,
            highest_risk_event_id=hi_id,
            highest_risk_score=hi_score,
            screening_completeness=overall_comp,
            computation_time_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            algorithm_version=risk_service.RISK_ALGORITHM_VERSION,
        )
        return BatchRiskAssessmentResponse(summary=summary, assessments=assessments)
    except InvalidParametersError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SatelliteNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
