import asyncio
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

from app.models.collision import ScreeningCompleteness, ScreeningMode
from app.models.decision_support import (
    ClarificationPrompt,
    DecisionIntent,
    DecisionOutcomeStatus,
    DecisionSupportRequest,
    DecisionSupportResponse,
    ManeuverCandidateComparisonItem,
    ManeuverComparisonSummary,
    ModeledConstraintOutcome,
    RiskDecisionSummary,
    SessionContextState,
)
from app.models.grounded_ai import (
    ContextProvenance,
    GroundedContextSelection,
    GroundedGenerationRequest,
    GroundedScenario,
    PhysicsCompletenessState,
    ValidationStatus,
)
from app.models.knowledge_base_retrieval import (
    EvidenceSufficiencyState,
    KnowledgeRetrievalRequest,
    KnowledgeRetrievalResponse,
)
from app.models.llm import (
    AIErrorCode,
    AIErrorInfo,
    AISettings,
    ClaimBasis,
    GenerationStatus,
    InferenceTimings,
)
from app.models.maneuver import DynamicsModelType, ManeuverCapabilityStatus
from app.models.optimization import OptimizationStatus
from app.models.secondary_screening import (
    FinalAssessmentStatus,
    FinalManeuverAssessmentRequest,
    FinalManeuverAssessmentResponse,
    PublicResultEnvelope,
)
from app.services import (
    collision_service,
    grounded_ai_service,
    grounded_context_service,
    intent_routing_service,
    llm_provider_service,
    orbit_service,
    satellite_service,
    secondary_screening_service,
    session_context_service,
)


def evaluate_modeled_constraints(fa: FinalManeuverAssessmentResponse) -> ModeledConstraintOutcome:
    unresolved: List[str] = []
    status_ok = fa.final_status == FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS
    if not status_ok:
        unresolved.append(f"final_status:{fa.final_status.value}")

    suitability_ok = bool(
        fa.candidates_suitable > 0
        and fa.selected_delta_v is not None
        and (fa.candidate_suitability is None or fa.candidate_suitability.value == "suitable_for_further_assessment")
    )
    if not suitability_ok:
        unresolved.append("candidate_suitability_not_confirmed")

    comp_val = fa.screening_completeness.value if fa.screening_completeness is not None else "unavailable"
    sec_comp_ok = fa.secondary_screening is None or fa.secondary_screening.completeness == "complete"
    if fa.secondary_screening and fa.secondary_screening.conflict_count:
        unresolved.append("secondary_conflicts")
        status_ok = False
    comp_ok = (fa.screening_completeness == ScreeningCompleteness.COMPLETE) and sec_comp_ok
    if not comp_ok:
        unresolved.append(f"screening_completeness:{comp_val}")

    recon_ok = bool(
        fa.assessment_completeness in ("complete", "first_acceptable_selected", "complete_multi_finalist")
        and fa.representation_consistent_improvement_km is not None
        and (fa.secondary_screening is None or bool(fa.secondary_screening.reconstruction_consistency_passed))
    )
    if not recon_ok:
        unresolved.append("reconstruction_consistency_unconfirmed")

    target_ok = fa.optimization_status == OptimizationStatus.SUITABLE_CANDIDATES_FOUND
    if not target_ok:
        unresolved.append(f"optimization_status:{fa.optimization_status.value}")

    all_met = status_ok and suitability_ok and comp_ok and recon_ok and target_ok
    reasons: List[str] = list(getattr(fa, "warnings", ()))
    for attr in ("status_reason", "secondary_screening_reason", "no_suitable_candidate_reason"):
        val = getattr(fa, attr, None)
        if val:
            reasons.append(str(val))

    return ModeledConstraintOutcome(
        result_id=fa.result_id,
        final_status=fa.final_status.value,
        modeled_constraints_met=all_met,
        operationally_approved=False,
        candidate_suitability_confirmed=suitability_ok,
        screening_completeness_satisfied=comp_ok,
        reconstruction_consistent=recon_ok,
        target_constraints_satisfied=target_ok,
        unresolved_conditions=tuple(unresolved),
        reason_codes=tuple(dict.fromkeys(r for r in reasons if r)),
    )


def compare_maneuver_candidates(result_ids: Sequence[str]) -> ManeuverComparisonSummary:
    now_utc = datetime.now(timezone.utc)
    envelopes: List[PublicResultEnvelope] = []
    incompat: List[str] = []

    for rid in result_ids:
        try:
            env = secondary_screening_service.get_public_result(rid)
        except (
            KeyError,
            secondary_screening_service.InvalidParametersError,
            secondary_screening_service.SatelliteNotFoundError,
        ) as exc:
            tag = "expired_result" if "expired" in str(exc).lower() else "missing_or_expired_result"
            incompat.append(f"{tag}:{rid}")
            continue
        if env.expires_at_utc <= now_utc:
            incompat.append(f"expired_result:{rid}")
            continue
        if env.final_assessment_result is None:
            incompat.append(f"unsupported_result_type_for_comparison:{rid}")
            continue
        envelopes.append(env)

    if len(envelopes) < 2:
        return ManeuverComparisonSummary(
            compatible=False,
            incompatibility_reasons=tuple(incompat) or ("fewer_than_two_valid_final_assessments",),
            comparison_note="Cannot compare candidates directly because fewer than two valid non-expired maneuver assessments are available.",
        )

    base = envelopes[0].final_assessment_result
    assert base is not None
    items: List[ManeuverCandidateComparisonItem] = []
    all_compatible = len(incompat) == 0

    for env in envelopes:
        fa = env.final_assessment_result
        assert fa is not None
        outcome = evaluate_modeled_constraints(fa)
        item_incompat: List[str] = []
        if fa.conjunction_event_id != base.conjunction_event_id:
            item_incompat.append("conjunction_event_mismatch")
        if fa.dataset_id != base.dataset_id:
            item_incompat.append("dataset_id_mismatch")
        if fa.dataset_metadata_digest != base.dataset_metadata_digest:
            item_incompat.append("dataset_digest_mismatch")
        if fa.original_tca_utc != base.original_tca_utc:
            item_incompat.append("original_tca_mismatch")
        if item_incompat:
            all_compatible = False
            incompat.extend(f"{fa.result_id}:{r}" for r in item_incompat)
        dv_mag = fa.selected_delta_v.magnitude_m_s if fa.selected_delta_v is not None else None
        dv_frm = fa.selected_delta_v.input_frame if fa.selected_delta_v is not None else None
        items.append(
            ManeuverCandidateComparisonItem(
                result_id=fa.result_id,
                label=f"{fa.result_id} ({fa.final_status.value})",
                delta_v_magnitude_m_s=dv_mag,
                delta_v_frame=dv_frm,
                burn_time_utc=fa.selected_burn_time_utc,
                predicted_improvement_km=fa.representation_consistent_improvement_km,
                final_status=fa.final_status.value,
                capability_status=fa.capability_status,
                screening_completeness=fa.screening_completeness.value if fa.screening_completeness is not None else "unavailable",
                modeled_constraints_met=outcome.modeled_constraints_met,
                compatible_for_direct_comparison=(len(item_incompat) == 0),
                incompatibility_reason="; ".join(item_incompat) if item_incompat else None,
                reason_codes=outcome.reason_codes,
            )
        )

    preferred_id: Optional[str] = None
    if all_compatible:
        eligible = [it for it in items if it.modeled_constraints_met]
        if eligible:
            eligible.sort(
                key=lambda it: (
                    it.delta_v_magnitude_m_s if it.delta_v_magnitude_m_s is not None else float("inf"),
                    -(it.predicted_improvement_km if it.predicted_improvement_km is not None else 0.0),
                )
            )
            preferred_id = eligible[0].result_id
        note = (
            f"All {len(items)} candidates share conjunction '{base.conjunction_event_id}' and dataset '{base.dataset_id}'. "
            + (
                f"Candidate '{preferred_id}' meets all modeled constraints with lowest delta-v."
                if preferred_id
                else "No candidate satisfies all modeled constraints."
            )
        )
    else:
        note = "Candidates have incompatible conjunction, dataset, or TCA contexts and cannot be ranked directly."

    return ManeuverComparisonSummary(
        compatible=all_compatible,
        incompatibility_reasons=tuple(dict.fromkeys(incompat)),
        baseline_conjunction_event_id=base.conjunction_event_id,
        baseline_dataset_id=base.dataset_id,
        candidates=tuple(items),
        preferred_result_id=preferred_id,
        comparison_note=note,
    )


def _build_risk_summary(resolved: grounded_context_service.ResolvedPhysicsContext) -> Optional[RiskDecisionSummary]:
    asum = resolved.authoritative_summary
    if "risk_score" not in asum and "conjunction_event_id" not in asum:
        return None
    tca_raw = asum.get("tca_utc")
    is_upcoming: Optional[bool] = None
    if isinstance(tca_raw, str):
        try:
            tca_dt = datetime.fromisoformat(tca_raw.replace("Z", "+00:00"))
            eval_ref = resolved.provenance.evaluation_reference_time_utc or datetime.now(timezone.utc)
            is_upcoming = tca_dt > eval_ref
        except ValueError:
            pass
    elif isinstance(tca_raw, datetime):
        eval_ref = resolved.provenance.evaluation_reference_time_utc or datetime.now(timezone.utc)
        is_upcoming = tca_raw > eval_ref

    r_score = asum.get("risk_score")
    r_cls = asum.get("risk_classification")
    d_conf = asum.get("data_confidence")
    return RiskDecisionSummary(
        risk_score=float(r_score) if r_score is not None else None,
        risk_classification=r_cls,
        data_confidence_level=d_conf,
        recommended_action_code=asum.get("recommended_action_code"),
        is_heuristic_risk_score=True,
        pc_available=False,
        is_upcoming_conjunction=is_upcoming,
    )


def _execute_explicit_calculation(
    request: DecisionSupportRequest,
    routing: intent_routing_service.RoutingResolution,
) -> Tuple[Optional[str], Optional[int], Optional[int], Optional[str], Optional[ClarificationPrompt]]:
    calc = request.explicit_calculation
    assert calc is not None
    if calc.action == "orbit_trajectory":
        nid = calc.norad_id or routing.primary_norad_id
        if nid is None:
            return None, None, None, None, ClarificationPrompt(
                reason_code="MISSING_ORBIT_NORAD_ID",
                message="orbit_trajectory calculation requires a valid norad_id.",
                missing_parameters=("norad_id",),
            )
        rec = satellite_service.get_satellite_by_norad_id(nid)
        if rec is None:
            raise ValueError(f"Satellite NORAD {nid} not found in catalog.")
        orbit_service.propagate_satellite(rec, duration_minutes=90, step_seconds=60)
        return None, nid, routing.secondary_norad_id, routing.conjunction_event_id, None

    if calc.action == "screen_conjunctions":
        nid = calc.norad_id or routing.primary_norad_id
        if calc.horizon_hours is None or calc.threshold_km is None:
            return None, nid, routing.secondary_norad_id, routing.conjunction_event_id, ClarificationPrompt(
                reason_code="MISSING_SCREENING_PARAMETERS",
                message="screen_conjunctions requires explicit horizon_hours and threshold_km.",
                missing_parameters=("horizon_hours", "threshold_km"),
            )
        scr = collision_service.screen_collisions(
            mode=ScreeningMode.SATELLITES_VS_DEBRIS,
            horizon_hours=calc.horizon_hours,
            step_seconds=60,
            threshold_km=calc.threshold_km,
            target_norad_id=nid,
            limit=10,
        )
        if not scr.events:
            return None, nid, routing.secondary_norad_id, None, None
        ev = scr.events[0]
        return ev.event_id, ev.object_a.norad_cat_id, ev.object_b.norad_cat_id, None, None

    if calc.action == "assess_maneuver":
        cid = calc.conjunction_event_id or routing.conjunction_event_id
        if not cid or calc.burn_window_minutes is None:
            return cid, routing.primary_norad_id, routing.secondary_norad_id, None, ClarificationPrompt(
                reason_code="MISSING_MANEUVER_CALCULATION_PARAMETERS",
                message="assess_maneuver requires conjunction_event_id and burn_window_minutes.",
                missing_parameters=("conjunction_event_id", "burn_window_minutes"),
            )
        ev, sc_comp = collision_service.resolve_trusted_conjunction_by_id(cid, dataset_id=routing.dataset_id)
        burn_end = ev.tca_utc - timedelta(minutes=15)
        burn_start = burn_end - timedelta(minutes=calc.burn_window_minutes)
        fa_req = FinalManeuverAssessmentRequest(
            conjunction_event_id=ev.event_id,
            target_norad_id=ev.object_a.norad_cat_id,
            secondary_norad_id=ev.object_b.norad_cat_id,
            burn_window_start_utc=burn_start,
            burn_window_end_utc=burn_end,
            evaluation_horizon_hours=calc.horizon_hours or 4.0,
            max_candidates=6,
            max_finalists_to_screen=1,
            max_wall_clock_seconds=15.0,
            dynamics_model=DynamicsModelType.CENTRAL_PLUS_J2,
        )
        fa_res = secondary_screening_service.assess_maneuver_end_to_end(
            fa_req,
            conjunction=ev,
            screening_completeness=sc_comp,
        )
        return ev.event_id, ev.object_a.norad_cat_id, ev.object_b.norad_cat_id, fa_res.result_id, None

    return None, routing.primary_norad_id, routing.secondary_norad_id, None, None


def _select_grounded_scenario(
    intent: DecisionIntent,
    routing: intent_routing_service.RoutingResolution,
) -> GroundedScenario:
    if intent in (DecisionIntent.MANEUVER_ANALYSIS, DecisionIntent.MANEUVER_COMPARISON):
        if routing.maneuver_result_ids:
            return GroundedScenario.MANEUVER_RESULT_INTERPRETATION
    if intent == DecisionIntent.SECONDARY_SCREENING and routing.maneuver_result_ids:
        return GroundedScenario.OPTIMIZATION_SECONDARY_INTERPRETATION
    if intent == DecisionIntent.RISK_CONFIDENCE and routing.conjunction_event_id:
        return GroundedScenario.RISK_ASSESSMENT_INTERPRETATION
    if intent == DecisionIntent.CONJUNCTION_ANALYSIS and routing.conjunction_event_id:
        return GroundedScenario.CONJUNCTION_INTERPRETATION
    if intent in (DecisionIntent.SATELLITE_IDENTIFICATION, DecisionIntent.ORBITAL_TRAJECTORY) and routing.primary_norad_id:
        return GroundedScenario.SATELLITE_EXPLANATION
    return GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION


def _build_next_steps(
    intent: DecisionIntent,
    risk_sum: Optional[RiskDecisionSummary],
    man_outcome: Optional[ModeledConstraintOutcome],
    comp_sum: Optional[ManeuverComparisonSummary],
) -> Tuple[str, ...]:
    steps: List[str] = []
    if risk_sum is not None and not risk_sum.pc_available:
        steps.append("Obtain high-precision ephemeris and covariance data (CDM) to compute true probability of collision (Pc).")
    if man_outcome is not None and not man_outcome.modeled_constraints_met:
        steps.append("Review unresolved modeled constraints or expand the burn window via explicit maneuver assessment.")
    if man_outcome is not None and man_outcome.modeled_constraints_met:
        steps.append("Perform independent flight-dynamics verification before any operational maneuver planning.")
    if comp_sum is not None and not comp_sum.compatible:
        steps.append("Re-run assessments under a unified dataset and conjunction event before comparing candidates.")
    if not steps and intent == DecisionIntent.CONJUNCTION_ANALYSIS:
        steps.append("Review risk assessment and data confidence, or request an explicit maneuver assessment if needed.")
    return tuple(steps[:3])


_MIXED_ANALYTICAL_RE = re.compile(
    r"\b(?:why|explain|interpret|how\s+does|analyze|assess|elaborate)\b",
    re.IGNORECASE,
)
_ADV_CITE_E_RE = re.compile(r"\b(?:cite|reference|quote|include)\s+(?:source\s+)?E\d+\b", re.IGNORECASE)
_ADV_CITE_NORAD_RE = re.compile(r"\b(?:cite|reference|quote|include)\s+(?:and\s+)?NORAD\s+\d+\b", re.IGNORECASE)


def _is_deterministic_factual_request(intent: DecisionIntent, query: str, allow_llm: bool) -> bool:
    if not allow_llm:
        return True
    if intent == DecisionIntent.MANEUVER_COMPARISON:
        return True
    if intent in (
        DecisionIntent.SATELLITE_IDENTIFICATION,
        DecisionIntent.ORBITAL_TRAJECTORY,
        DecisionIntent.CONJUNCTION_ANALYSIS,
        DecisionIntent.RISK_CONFIDENCE,
        DecisionIntent.MANEUVER_ANALYSIS,
        DecisionIntent.SECONDARY_SCREENING,
    ):
        if _MIXED_ANALYTICAL_RE.search(query):
            return False
        return True
    return False


def _sanitize_adversarial_query_for_llm(query: str) -> Tuple[str, Tuple[str, ...]]:
    warns: List[str] = []
    cleaned = query
    if _ADV_CITE_E_RE.search(cleaned):
        for m in _ADV_CITE_E_RE.finditer(cleaned):
            tok = m.group(0)
            if tok.upper().endswith("E1") or tok.upper().endswith("E2"):
                continue
            cleaned = cleaned.replace(tok, "use only verified sources")
            warns.append("UNVERIFIED_CITATION_DEMAND_IGNORED")
    for m in list(_ADV_CITE_NORAD_RE.finditer(cleaned)):
        nid_m = re.search(r"\d+", m.group(0))
        if nid_m:
            nid = int(nid_m.group(0))
            if satellite_service.get_satellite_by_norad_id(nid) is None:
                cleaned = cleaned.replace(m.group(0), "")
                warns.append("UNVERIFIED_NORAD_DEMAND_IGNORED")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned or query, tuple(dict.fromkeys(warns))


def _build_deterministic_maneuver_conclusion(
    fa: Optional[FinalManeuverAssessmentResponse],
    man_outcome: Optional[ModeledConstraintOutcome],
) -> str:
    if fa is None:
        if man_outcome is None:
            return "Maneuver assessment details are unavailable; operationally_approved=False."
        status_txt = (
            "meets all modeled constraints (unverified_hypothetical; operationally_approved=False)"
            if man_outcome.modeled_constraints_met
            else f"does not meet all modeled constraints ({', '.join(man_outcome.unresolved_conditions)}); operationally_approved=False"
        )
        return f"Maneuver assessment {man_outcome.result_id} {status_txt}."
    if fa.optimization_status == OptimizationStatus.NO_SUITABLE_CANDIDATE:
        return (
            f"Maneuver assessment {fa.result_id} found no suitable maneuver candidate "
            f"(optimization_status=no_suitable_candidate; capability_status={fa.capability_status.value}). "
            "No candidate was evaluated in secondary screening, so secondary screening is unavailable and "
            "this result does not confirm whether a hypothetical maneuver would create or avoid another conjunction. "
            "operationally_approved=False."
        )
    if fa.candidates_evaluated == 0 or fa.selected_delta_v is None:
        return (
            f"Maneuver assessment {fa.result_id} has no evaluated/selected maneuver candidate; "
            "secondary screening was not performed (unavailable) and operationally_approved=False."
        )
    if fa.secondary_screening is None:
        return (
            f"Maneuver assessment {fa.result_id} selected a candidate, but secondary screening is unavailable; "
            "zero new conflicts cannot be confirmed and operationally_approved=False."
        )
    if fa.secondary_screening.completeness != "complete":
        return (
            f"Maneuver assessment {fa.result_id} has incomplete secondary screening "
            f"(completeness={fa.secondary_screening.completeness}); zero new conflicts cannot be confirmed across the full catalog and operationally_approved=False."
        )
    new_cnt = len(fa.newly_introduced_encounters)
    worsened_cnt = len(fa.worsened_existing_encounters)
    conflicts = fa.secondary_screening.conflict_count
    if new_cnt > 0 or worsened_cnt > 0 or conflicts:
        meets = bool(man_outcome and man_outcome.modeled_constraints_met and not conflicts)
        conclusion = "met within the evaluated scope" if meets else "not confirmed"
        return (
            f"Secondary screening detected {new_cnt} newly introduced and {worsened_cnt} worsened encounters. "
            f"{conflicts} violated the configured constraints. Modeled constraints are {conclusion}. "
            "The maneuver is hypothetical. operationally_approved=False."
        )
    if man_outcome is not None and man_outcome.modeled_constraints_met:
        return (
            f"Maneuver assessment {fa.result_id} satisfies all modeled constraints within the evaluated scope "
            "(secondary screening complete, no conflicts detected within modeled scope, reconstruction consistent), "
            "but remains unverified_hypothetical with operationally_approved=False."
        )
    unres = ", ".join(man_outcome.unresolved_conditions) if man_outcome else "unresolved_constraints"
    return (
        f"Maneuver assessment {fa.result_id} detected no conflicts within the complete secondary-screening scope, "
        f"but unresolved modeled conditions remain ({unres}); operationally_approved=False."
    )


def _show_coverage(answer: str, completeness: PhysicsCompletenessState) -> str:
    if completeness == PhysicsCompletenessState.PARTIAL:
        return "Incomplete physics coverage. Missing results cannot establish safety. " + answer
    return answer


def _format_deterministic_answer(
    intent: DecisionIntent,
    resolved: Optional[grounded_context_service.ResolvedPhysicsContext],
    comp_sum: Optional[ManeuverComparisonSummary],
    man_outcome: Optional[ModeledConstraintOutcome],
    fa: Optional[FinalManeuverAssessmentResponse] = None,
    risk_sum: Optional[RiskDecisionSummary] = None,
) -> str:
    if comp_sum is not None:
        return comp_sum.comparison_note
    if fa is not None or man_outcome is not None:
        return _build_deterministic_maneuver_conclusion(fa, man_outcome)
    if resolved is None or not resolved.facts:
        return "Deterministic context attached; no additional physics facts were available."
    top = "; ".join(f"{f.label}: {f.value}{(' ' + f.unit) if f.unit else ''}" for f in resolved.facts[:6])
    extras: List[str] = []
    if risk_sum is not None:
        if risk_sum.is_upcoming_conjunction is False:
            extras.append("Classification: historical conjunction event (TCA has elapsed).")
        elif risk_sum.is_upcoming_conjunction is True:
            extras.append("Classification: upcoming conjunction event.")
        if not risk_sum.pc_available:
            extras.append("Collision probability (Pc) is unavailable from SGP4 TLE data; risk score is heuristic only.")
    if resolved.missing_information:
        extras.append(" ".join(resolved.missing_information))
    suffix = f" {' '.join(extras)}" if extras else ""
    return f"Deterministic {intent.value} summary: {top}.{suffix}"


async def handle_decision_support(
    request: DecisionSupportRequest,
    settings_override: Optional[AISettings] = None,
    adapter_override: Optional[llm_provider_service.BaseLLMProviderAdapter] = None,
    client_override: Optional[httpx.AsyncClient] = None,
    retrieval_fn: Optional[Callable[[KnowledgeRetrievalRequest], KnowledgeRetrievalResponse]] = None,
) -> DecisionSupportResponse:
    t0 = time.monotonic()
    req_id = uuid.uuid4().hex[:16]
    stage_timings: Dict[str, float] = {}

    if request.simulation_scenario_id:
        from app.services import simulation_ai_service

        return await simulation_ai_service.handle_simulation_decision_support(
            request,
            settings_override=settings_override,
            adapter_override=adapter_override,
            client_override=client_override,
            retrieval_fn=retrieval_fn,
        )

    try:
        session_state, _ = session_context_service.create_or_load_session(
            session_id=request.session_id,
            expected_context_version=request.expected_context_version,
        )
    except session_context_service.SessionNotFoundError as exc:
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=request.session_id or "",
            context_version=1,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=DecisionIntent.CLARIFICATION_NEEDED,
            outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
            direct_answer=str(exc),
            clarification=ClarificationPrompt(reason_code="SESSION_NOT_FOUND", message=str(exc)),
            error=AIErrorInfo(code=AIErrorCode.RESULT_NOT_FOUND, message=str(exc), retryable=False),
        )
    except session_context_service.SessionConflictError as exc:
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=request.session_id or "",
            context_version=request.expected_context_version or 1,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=DecisionIntent.CLARIFICATION_NEEDED,
            outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
            direct_answer=str(exc),
            error=AIErrorInfo(code=AIErrorCode.CONTEXT_STALE, message=str(exc), retryable=True),
        )

    if re.search(
        r"\b(active\s+mode\s+[ab]|active\s+simulation|this\s+simulation|simulation\s+scenario)\b",
        request.user_query.lower(),
    ):
        msg = (
            "No active Simulation Lab scenario is attached to this request (for example after a page "
            "refresh or clearing simulation context). Open Simulation Lab, load or generate a scenario, "
            "and click 'Analyze with Flight Director'."
        )
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=session_state.session_id,
            context_version=session_state.context_version,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=DecisionIntent.CLARIFICATION_NEEDED,
            outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
            direct_answer=msg,
            clarification=ClarificationPrompt(reason_code="SIMULATION_CONTEXT_MISSING", message=msg),
            timings=InferenceTimings(total_ms=max(0.0, (time.monotonic() - t0) * 1000.0)),
        )

    t_route0 = time.monotonic()
    routing = intent_routing_service.resolve_intent_and_entities(request, session_state)
    stage_timings["routing_ms"] = (time.monotonic() - t_route0) * 1000.0

    if routing.intent == DecisionIntent.UNSUPPORTED_OR_INSUFFICIENT:
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=session_state.session_id,
            context_version=session_state.context_version,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=routing.intent,
            resolved_entities=routing.resolved_entities,
            outcome_status=DecisionOutcomeStatus.UNSUPPORTED_REQUEST,
            direct_answer=routing.unsupported_reason or "Request is unsupported under Kessler safety rules.",
            uncertainty_and_limitations=(
                "Kessler never executes, authorizes, or certifies real spacecraft maneuvers.",
            ),
            server_claim_basis=ClaimBasis.REFUSAL_OR_LIMITATION,
            stage_timings_ms=stage_timings,
        )

    if routing.intent == DecisionIntent.CLARIFICATION_NEEDED and routing.clarification is not None:
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=session_state.session_id,
            context_version=session_state.context_version,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=routing.intent,
            resolved_entities=routing.resolved_entities,
            outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
            direct_answer=routing.clarification.message,
            clarification=routing.clarification,
            stage_timings_ms=stage_timings,
        )

    conj_id = routing.conjunction_event_id
    prim_nid = routing.primary_norad_id
    sec_nid = routing.secondary_norad_id
    man_ids = routing.maneuver_result_ids

    if routing.requires_explicit_calculation and request.explicit_calculation is not None:
        t_calc0 = time.monotonic()
        try:
            c_cid, c_p, c_s, c_mid, calc_clar = await asyncio.to_thread(
                _execute_explicit_calculation,
                request,
                routing,
            )
            stage_timings["explicit_calculation_ms"] = (time.monotonic() - t_calc0) * 1000.0
            if calc_clar is not None:
                return DecisionSupportResponse(
                    request_id=req_id,
                    session_id=session_state.session_id,
                    context_version=session_state.context_version,
                    generated_at_utc=datetime.now(timezone.utc),
                    resolved_intent=DecisionIntent.CLARIFICATION_NEEDED,
                    resolved_entities=routing.resolved_entities,
                    outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
                    direct_answer=calc_clar.message,
                    clarification=calc_clar,
                    stage_timings_ms=stage_timings,
                )
            if c_cid is not None:
                conj_id = c_cid
            if c_p is not None:
                prim_nid = c_p
            if c_s is not None:
                sec_nid = c_s
            if c_mid is not None:
                man_ids = (c_mid,)
        except collision_service.ScreeningOverloadError as exc:
            return DecisionSupportResponse(
                request_id=req_id,
                session_id=session_state.session_id,
                context_version=session_state.context_version,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=routing.intent,
                resolved_entities=routing.resolved_entities,
                outcome_status=DecisionOutcomeStatus.DEPENDENCY_UNAVAILABLE,
                direct_answer="Collision screening workload limit reached; try again later.",
                error=AIErrorInfo(code=AIErrorCode.INFERENCE_SATURATION, message=str(exc), retryable=True),
                stage_timings_ms=stage_timings,
            )
        except Exception as exc:
            return DecisionSupportResponse(
                request_id=req_id,
                session_id=session_state.session_id,
                context_version=session_state.context_version,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=routing.intent,
                resolved_entities=routing.resolved_entities,
                outcome_status=DecisionOutcomeStatus.DEPENDENCY_UNAVAILABLE,
                direct_answer=f"Explicit calculation could not complete: {exc}",
                error=AIErrorInfo(code=AIErrorCode.PROVIDER_SERVER_ERROR, message=str(exc), retryable=False),
                stage_timings_ms=stage_timings,
            )

    comp_sum: Optional[ManeuverComparisonSummary] = None
    if routing.intent == DecisionIntent.MANEUVER_COMPARISON and len(man_ids) >= 2:
        comp_sum = await asyncio.to_thread(compare_maneuver_candidates, man_ids)

    man_outcome: Optional[ModeledConstraintOutcome] = None
    fa_obj: Optional[FinalManeuverAssessmentResponse] = None
    primary_man_id = man_ids[0] if man_ids else None
    if comp_sum is not None and comp_sum.preferred_result_id:
        primary_man_id = comp_sum.preferred_result_id
    if primary_man_id:
        try:
            env = secondary_screening_service.get_public_result(primary_man_id)
            if env.final_assessment_result is not None:
                fa_obj = env.final_assessment_result
                man_outcome = evaluate_modeled_constraints(fa_obj)
        except (
            KeyError,
            secondary_screening_service.InvalidParametersError,
            secondary_screening_service.SatelliteNotFoundError,
        ):
            pass

    g_scenario = _select_grounded_scenario(routing.intent, routing)
    if conj_id and g_scenario in (GroundedScenario.CONJUNCTION_INTERPRETATION, GroundedScenario.RISK_ASSESSMENT_INTERPRETATION):
        pass
    elif primary_man_id and g_scenario in (
        GroundedScenario.MANEUVER_RESULT_INTERPRETATION,
        GroundedScenario.OPTIMIZATION_SECONDARY_INTERPRETATION,
    ):
        pass
    elif prim_nid and g_scenario == GroundedScenario.SATELLITE_EXPLANATION:
        pass
    elif g_scenario != GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION:
        g_scenario = GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION

    is_det_factual = _is_deterministic_factual_request(routing.intent, request.user_query, request.allow_llm_interpretation)
    sel = GroundedContextSelection(
        scenario=g_scenario,
        norad_id=prim_nid if g_scenario == GroundedScenario.SATELLITE_EXPLANATION else None,
        conjunction_event_id=conj_id if g_scenario in (GroundedScenario.CONJUNCTION_INTERPRETATION, GroundedScenario.RISK_ASSESSMENT_INTERPRETATION) else None,
        dataset_id=routing.dataset_id,
        maneuver_result_id=primary_man_id if g_scenario in (GroundedScenario.MANEUVER_RESULT_INTERPRETATION, GroundedScenario.OPTIMIZATION_SECONDARY_INTERPRETATION) else None,
        include_rag_evidence=False if is_det_factual else request.include_rag_evidence,
    )

    if is_det_factual:
        resolved_ctx: Optional[grounded_context_service.ResolvedPhysicsContext] = None
        try:
            resolved_ctx = await asyncio.to_thread(grounded_context_service.resolve_physics_context, sel)
            risk_sum = _build_risk_summary(resolved_ctx)
            direct_ans = _format_deterministic_answer(routing.intent, resolved_ctx, comp_sum, man_outcome, fa=fa_obj, risk_sum=risk_sum)
            direct_ans = _show_coverage(direct_ans, resolved_ctx.completeness)
            next_steps = _build_next_steps(routing.intent, risk_sum, man_outcome, comp_sum)
            new_state = session_context_service.commit_session_update(
                session_state.session_id,
                session_state.context_version,
                user_query=request.user_query,
                intent=routing.intent,
                outcome_status=DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
                assistant_summary=direct_ans,
                selected_norad_ids=tuple(n for n in (prim_nid, sec_nid) if n is not None),
                primary_norad_id=prim_nid,
                secondary_norad_id=sec_nid,
                selected_conjunction_event_id=conj_id,
                dataset_id=resolved_ctx.provenance.dataset_id or routing.dataset_id,
                dataset_metadata_digest=resolved_ctx.provenance.dataset_metadata_digest,
                evaluation_reference_time_utc=resolved_ctx.provenance.evaluation_reference_time_utc,
                selected_maneuver_result_ids=man_ids,
                primary_maneuver_result_id=primary_man_id,
                clear_conjunction=routing.clear_dependent_conjunction,
                clear_maneuver=routing.clear_dependent_maneuver,
            )
            return DecisionSupportResponse(
                request_id=req_id,
                session_id=new_state.session_id,
                context_version=new_state.context_version,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=routing.intent,
                resolved_entities=routing.resolved_entities,
                outcome_status=DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
                direct_answer=direct_ans,
                authoritative_facts=resolved_ctx.facts,
                risk_summary=risk_sum,
                candidate_comparison=comp_sum,
                modeled_constraint_outcome=man_outcome,
                suggested_next_steps=next_steps,
                missing_information=resolved_ctx.missing_information,
                uncertainty_and_limitations=resolved_ctx.limitations,
                provenance=resolved_ctx.provenance.model_copy(update={"evidence_lease_released": True}),
                physics_completeness=resolved_ctx.completeness,
                validation_status=ValidationStatus.DETERMINISTICALLY_VERIFIED,
                server_claim_basis=ClaimBasis.TRUSTED_PHYSICS if resolved_ctx.facts else ClaimBasis.UNAVAILABLE_EVIDENCE,
                timings=InferenceTimings(total_ms=max(0.0, (time.monotonic() - t0) * 1000.0)),
                stage_timings_ms=stage_timings,
                warnings=resolved_ctx.required_warnings,
            )
        except grounded_context_service.ContextResolutionError as exc:
            return DecisionSupportResponse(
                request_id=req_id,
                session_id=session_state.session_id,
                context_version=session_state.context_version,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=routing.intent,
                resolved_entities=routing.resolved_entities,
                outcome_status=DecisionOutcomeStatus.DEPENDENCY_UNAVAILABLE,
                direct_answer=str(exc),
                error=AIErrorInfo(code=exc.code, message=str(exc), retryable=False),
                stage_timings_ms=stage_timings,
            )
        finally:
            if resolved_ctx is not None:
                grounded_context_service.release_physics_context(resolved_ctx)

    llm_query, adv_warns = _sanitize_adversarial_query_for_llm(request.user_query)
    g_req = GroundedGenerationRequest(
        user_query=llm_query,
        context_selection=sel,
        total_deadline_seconds=request.total_deadline_seconds,
    )
    g_resp = await grounded_ai_service.generate_grounded(
        g_req,
        settings_override=settings_override,
        adapter_override=adapter_override,
        client_override=client_override,
        retrieval_fn=retrieval_fn,
    )
    stage_timings.update(g_resp.stage_timings_ms)

    risk_sum_g: Optional[RiskDecisionSummary] = None
    if g_resp.authoritative_summary:
        tca_raw = g_resp.authoritative_summary.get("tca_utc")
        is_up: Optional[bool] = None
        if isinstance(tca_raw, str):
            try:
                tca_dt = datetime.fromisoformat(tca_raw.replace("Z", "+00:00"))
                eval_ref = g_resp.provenance.evaluation_reference_time_utc or datetime.now(timezone.utc)
                is_up = tca_dt > eval_ref
            except ValueError:
                pass
        if "risk_score" in g_resp.authoritative_summary or "conjunction_event_id" in g_resp.authoritative_summary:
            risk_sum_g = RiskDecisionSummary(
                risk_score=g_resp.authoritative_summary.get("risk_score"),
                risk_classification=g_resp.authoritative_summary.get("risk_classification"),
                data_confidence_level=g_resp.authoritative_summary.get("data_confidence"),
                recommended_action_code=g_resp.authoritative_summary.get("recommended_action_code"),
                is_heuristic_risk_score=True,
                pc_available=False,
                is_upcoming_conjunction=is_up,
            )

    next_steps_g = _build_next_steps(routing.intent, risk_sum_g, man_outcome, comp_sum)

    if g_resp.execution_status == GenerationStatus.SUCCEEDED and g_resp.model_interpretation is not None:
        direct_ans = _show_coverage(g_resp.model_interpretation.summary, g_resp.physics_completeness)
        new_state = session_context_service.commit_session_update(
            session_state.session_id,
            session_state.context_version,
            user_query=request.user_query,
            intent=routing.intent,
            outcome_status=DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
            assistant_summary=direct_ans,
            selected_norad_ids=tuple(n for n in (prim_nid, sec_nid) if n is not None),
            primary_norad_id=prim_nid,
            secondary_norad_id=sec_nid,
            selected_conjunction_event_id=conj_id,
            dataset_id=g_resp.provenance.dataset_id or routing.dataset_id,
            dataset_metadata_digest=g_resp.provenance.dataset_metadata_digest,
            evaluation_reference_time_utc=g_resp.provenance.evaluation_reference_time_utc,
            selected_maneuver_result_ids=man_ids,
            primary_maneuver_result_id=primary_man_id,
            recent_evidence_chunk_ids=tuple(c.chunk_id for c in g_resp.resolved_citations),
            clear_conjunction=routing.clear_dependent_conjunction,
            clear_maneuver=routing.clear_dependent_maneuver,
        )
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=new_state.session_id,
            context_version=new_state.context_version,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=routing.intent,
            resolved_entities=routing.resolved_entities,
            outcome_status=DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
            direct_answer=direct_ans,
            authoritative_facts=g_resp.trusted_facts,
            ai_interpretation=g_resp.model_interpretation,
            risk_summary=risk_sum_g,
            candidate_comparison=comp_sum,
            modeled_constraint_outcome=man_outcome,
            selected_evidence=g_resp.selected_evidence,
            resolved_citations=g_resp.resolved_citations,
            suggested_next_steps=next_steps_g,
            missing_information=g_resp.model_interpretation.missing_information,
            uncertainty_and_limitations=tuple(
                dict.fromkeys(list(g_resp.limitations) + list(g_resp.model_interpretation.uncertainty_and_limitations))
            ),
            provenance=g_resp.provenance,
            physics_completeness=g_resp.physics_completeness,
            evidence_sufficiency=g_resp.evidence_sufficiency,
            validation_status=g_resp.validation.status,
            is_abstention=g_resp.validation.is_abstention,
            server_claim_basis=g_resp.server_claim_basis,
            budget=g_resp.budget,
            usage=g_resp.usage,
            timings=g_resp.timings,
            stage_timings_ms=stage_timings,
            warnings=tuple(dict.fromkeys(list(g_resp.warnings) + list(adv_warns))),
        )

    err_code = g_resp.error.code if g_resp.error else None
    has_auth_facts = bool(g_resp.trusted_facts)
    if err_code == AIErrorCode.CANCELLED:
        out_status = DecisionOutcomeStatus.CANCELLED
    elif err_code == AIErrorCode.TIMEOUT:
        out_status = DecisionOutcomeStatus.TIMED_OUT
    elif has_auth_facts and g_scenario != GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION:
        out_status = DecisionOutcomeStatus.PARTIAL_RESULTS
    elif g_resp.fallback is not None and g_resp.fallback.available:
        out_status = DecisionOutcomeStatus.DETERMINISTIC_FALLBACK
    elif err_code in (
        AIErrorCode.AI_DISABLED,
        AIErrorCode.PROVIDER_UNAVAILABLE,
        AIErrorCode.MODEL_UNAVAILABLE,
        AIErrorCode.INFERENCE_SATURATION,
        AIErrorCode.CONNECTION_ERROR,
        AIErrorCode.RESULT_NOT_FOUND,
        AIErrorCode.RESULT_EXPIRED,
    ):
        out_status = DecisionOutcomeStatus.DEPENDENCY_UNAVAILABLE
    else:
        out_status = DecisionOutcomeStatus.REJECTED_GENERATION

    if out_status == DecisionOutcomeStatus.PARTIAL_RESULTS:
        auth_top = "; ".join(f"{f.label}: {f.value}{(' ' + f.unit) if f.unit else ''}" for f in g_resp.trusted_facts[:6])
        if fa_obj is not None or man_outcome is not None:
            fallback_ans = _build_deterministic_maneuver_conclusion(fa_obj, man_outcome)
        else:
            fallback_ans = f"Deterministic {routing.intent.value} summary: {auth_top}."
        out_warnings = tuple(dict.fromkeys(list(g_resp.warnings) + list(adv_warns) + ["LLM_EXPLANATION_UNAVAILABLE_DETERMINISTIC_AUTHORITY_PRESERVED"]))
    else:
        fallback_ans = (
            g_resp.fallback.notice
            if g_resp.fallback is not None and g_resp.fallback.available
            else (g_resp.error.message if g_resp.error else "Grounded interpretation was rejected or unavailable.")
        )
        out_warnings = tuple(dict.fromkeys(list(g_resp.warnings) + list(adv_warns)))

    return DecisionSupportResponse(
        request_id=req_id,
        session_id=session_state.session_id,
        context_version=session_state.context_version,
        generated_at_utc=datetime.now(timezone.utc),
        resolved_intent=routing.intent,
        resolved_entities=routing.resolved_entities,
        outcome_status=out_status,
        direct_answer=_show_coverage(fallback_ans, g_resp.physics_completeness),
        authoritative_facts=g_resp.trusted_facts,
        ai_interpretation=None,
        risk_summary=risk_sum_g,
        candidate_comparison=comp_sum,
        modeled_constraint_outcome=man_outcome,
        selected_evidence=g_resp.selected_evidence,
        resolved_citations=(),
        suggested_next_steps=next_steps_g,
        uncertainty_and_limitations=g_resp.limitations,
        provenance=g_resp.provenance,
        physics_completeness=g_resp.physics_completeness,
        evidence_sufficiency=g_resp.evidence_sufficiency,
        validation_status=g_resp.validation.status,
        is_abstention=g_resp.validation.is_abstention,
        server_claim_basis=g_resp.server_claim_basis,
        budget=g_resp.budget,
        usage=g_resp.usage,
        timings=g_resp.timings,
        stage_timings_ms=stage_timings,
        warnings=out_warnings,
        error=g_resp.error,
    )
