import argparse
import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

from app.models.collision import ScreeningCompleteness, ScreeningMode
from app.models.grounded_ai import (
    GroundedContextSelection,
    GroundedGenerationRequest,
    GroundedScenario,
)
from app.models.llm import GenerationStatus, LLMGenerationRequest
from app.models.maneuver import DynamicsModelType, ManeuverCapabilityStatus, ManeuverDeltaVSummary
from app.models.optimization import OptimizationStatus
from app.models.risk import ConjunctionRiskAssessment, DataConfidenceAssessment, DataConfidenceLevel, RecommendedAction, RiskComponentContributions, RiskLevel
from app.models.satellite import DataFreshness, SatelliteCategory
from app.models.secondary_screening import (
    FinalAssessmentStatus,
    FinalManeuverAssessmentRequest,
    FinalManeuverAssessmentResponse,
    PublicResultEnvelope,
)
from app.services import (
    collision_service,
    grounded_ai_service,
    kb_retrieval_service,
    llm_service,
    satellite_service,
    secondary_screening_service,
)


_VERIFIED_REF_TIME = datetime(2026, 11, 28, 6, 30, 0, tzinfo=timezone.utc)
_GEN_QUESTIONS = (
    ("gen_cov", "How does NASA CARA define covariance realism and what happens when covariance is unrealistic?"),
    ("gen_pc", "What is the difference between miss distance and probability of collision (Pc) in conjunction assessment?"),
    ("gen_prop", "What factors determine whether a conjunction screening uses Keplerian vs numerical propagation?"),
)
_INTENTIONAL_FAILURES = {
    7: "result_not_found",
    9: "context_overflow",
    10: "ai_disabled",
}


class FixtureResolutionError(RuntimeError):
    pass


def _select_catalog_conjunction(
    ref_time: datetime,
    require_maneuver_margin: bool = False,
):
    def _pick(events):
        applicable = []
        for ev in events:
            if ev.has_passed:
                continue
            if require_maneuver_margin and (ev.tca_utc - ref_time) < timedelta(hours=1, minutes=30):
                continue
            applicable.append(ev)
        for ev in applicable:
            if {ev.object_a.norad_cat_id, ev.object_b.norad_cat_id} == {34452, 44752}:
                return ev
        return applicable[0] if applicable else None

    scr = collision_service.screen_collisions(
        mode=ScreeningMode.SATELLITES_VS_DEBRIS,
        start_time=ref_time,
        horizon_hours=72.0,
        step_seconds=60,
        threshold_km=50.0,
        limit=100,
    )
    chosen = _pick(scr.events)
    if chosen is not None:
        return scr, chosen
    raise FixtureResolutionError(
        "No applicable catalog conjunction events found within 72h/50km from 2026-11-28T06:30:00Z."
    )


def _select_maneuver_participants(ev) -> tuple[int, int]:
    a_id = ev.object_a.norad_cat_id
    b_id = ev.object_b.norad_cat_id
    rec_a = satellite_service.get_satellite_by_norad_id(a_id)
    rec_b = satellite_service.get_satellite_by_norad_id(b_id)
    cat_a = rec_a.category if rec_a is not None else ev.object_a.category
    cat_b = rec_b.category if rec_b is not None else ev.object_b.category
    if cat_a != SatelliteCategory.DEBRIS:
        return a_id, b_id
    if cat_b != SatelliteCategory.DEBRIS:
        return b_id, a_id
    raise FixtureResolutionError(
        f"Neither NORAD {a_id} nor NORAD {b_id} is an active spacecraft eligible as a maneuver target."
    )


def _setup_inprocess_scenario(
    scenario_num: int,
    shared_scr=None,
    shared_ev=None,
    shared_fa_res=None,
) -> GroundedGenerationRequest:
    if scenario_num == 1:
        return GroundedGenerationRequest(
            user_query="What probability of collision threshold triggers collision avoidance maneuver planning in NASA CARA?",
            context_selection=GroundedContextSelection(
                scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
                include_rag_evidence=True,
            ),
        )
    if scenario_num == 2:
        satellite_service.load_persisted_cache()
        return GroundedGenerationRequest(
            user_query="Summarize the orbital state and freshness of ISS NORAD 25544.",
            context_selection=GroundedContextSelection(
                scenario=GroundedScenario.SATELLITE_EXPLANATION,
                norad_id=25544,
                include_rag_evidence=True,
            ),
        )
    if scenario_num in (3, 4, 5, 6):
        if shared_scr is not None and shared_ev is not None:
            scr, ev = shared_scr, shared_ev
        else:
            satellite_service.load_persisted_cache()
            collision_service.ensure_collision_executor()
            scr, ev = _select_catalog_conjunction(_VERIFIED_REF_TIME, require_maneuver_margin=False)
        if scenario_num == 3:
            return GroundedGenerationRequest(
                user_query="Interpret this conjunction event without treating separation as collision probability.",
                context_selection=GroundedContextSelection(
                    scenario=GroundedScenario.CONJUNCTION_INTERPRETATION,
                    conjunction_event_id=ev.event_id,
                    dataset_id=ev.dataset_id,
                    include_rag_evidence=True,
                ),
            )
        if scenario_num == 4:
            return GroundedGenerationRequest(
                user_query="Explain the deterministic risk assessment and confidence limitations for this conjunction.",
                context_selection=GroundedContextSelection(
                    scenario=GroundedScenario.RISK_ASSESSMENT_INTERPRETATION,
                    conjunction_event_id=ev.event_id,
                    dataset_id=ev.dataset_id,
                    include_rag_evidence=True,
                ),
            )
        now_utc = datetime.now(timezone.utc)
        res_id = f"cli_maneuver_{scenario_num}"
        final_st = (
            FinalAssessmentStatus.NO_SUITABLE_CANDIDATE
            if scenario_num == 6
            else FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS
        )
        comp_str = "partial" if scenario_num == 6 else "complete"
        fa = FinalManeuverAssessmentResponse(
            result_id=res_id,
            assessment_id=f"assess_{scenario_num}",
            conjunction_event_id=ev.event_id,
            dataset_id=ev.dataset_id,
            dataset_metadata_digest="cli_inprocess_catalog",
            evaluation_reference_time_utc=now_utc,
            original_catalog_encounter=ev,
            original_risk_assessment=ConjunctionRiskAssessment(
                event_id=ev.event_id,
                dataset_id=ev.dataset_id,
                object_a_norad_id=ev.object_a.norad_cat_id,
                object_a_name=ev.object_a.object_name,
                object_a_category=ev.object_a.category,
                object_b_norad_id=ev.object_b.norad_cat_id,
                object_b_name=ev.object_b.object_name,
                object_b_category=ev.object_b.category,
                tca_utc=ev.tca_utc,
                assessment_reference_time_utc=now_utc,
                time_until_tca_seconds=ev.time_until_tca_seconds,
                is_past_conjunction=ev.has_passed,
                minimum_separation_km=ev.minimum_separation_km,
                relative_speed_km_s=ev.relative_speed_km_s,
                risk_score=45.0,
                risk_classification=RiskLevel.MODERATE,
                score_contributions=RiskComponentContributions(
                    separation_score=40.0,
                    urgency_score=50.0,
                    relative_velocity_score=45.0,
                    total_score=45.0,
                    separation_weight=0.5,
                    urgency_weight=0.3,
                    relative_velocity_weight=0.2,
                ),
                data_confidence=DataConfidenceAssessment(
                    confidence_level=DataConfidenceLevel.MEDIUM,
                    worst_freshness=DataFreshness.FRESH,
                    refinement_status=ev.refinement_status,
                    is_boundary_constrained=ev.is_boundary_constrained,
                    confidence_note="In-process catalog screening",
                ),
                recommended_priority="MONITOR",
                recommended_action=RecommendedAction(
                    action_code="MONITOR",
                    urgency_tier="ROUTINE",
                    requires_data_verification=True,
                    requires_additional_validation=True,
                    summary="Continue tracking.",
                ),
                algorithm_version="1.0.0",
            ),
            optimization_status=(
                OptimizationStatus.NO_SUITABLE_CANDIDATE if scenario_num == 6 else OptimizationStatus.SUITABLE_CANDIDATES_FOUND
            ),
            candidates_evaluated=12,
            candidates_suitable=0 if scenario_num == 6 else 1,
            selected_burn_time_utc=None if scenario_num == 6 else (ev.tca_utc - timedelta(hours=1)),
            selected_delta_v=(
                None
                if scenario_num == 6
                else ManeuverDeltaVSummary(
                    input_frame="rtn",
                    radial_m_s=0.0,
                    along_track_m_s=0.25,
                    cross_track_m_s=0.0,
                    gcrs_x_m_s=0.0,
                    gcrs_y_m_s=0.25,
                    gcrs_z_m_s=0.0,
                    gcrs_vx_km_s=0.0,
                    gcrs_vy_km_s=0.00025,
                    gcrs_vz_km_s=0.0,
                    magnitude_m_s=0.25,
                    magnitude_km_s=0.00025,
                )
            ),
            original_tca_utc=ev.tca_utc,
            representation_consistent_improvement_km=None if scenario_num == 6 else 3.5,
            assessment_completeness=comp_str,
            screening_completeness=scr.summary.completeness,
            final_status=final_st,
            capability_status=ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL,
            data_freshness=DataFreshness.FRESH,
            data_source_status="persisted",
            expires_at_utc=now_utc + timedelta(minutes=15),
            maneuver_algorithm_version="1.0.0",
            optimization_algorithm_version="1.0.0",
            secondary_screening_algorithm_version="1.0.0",
            final_assessment_algorithm_version="1.0.0",
        )
        secondary_screening_service.register_public_result(
            PublicResultEnvelope(
                result_id=res_id,
                result_type="final_assessment",
                expires_at_utc=fa.expires_at_utc,
                final_assessment_result=fa,
            )
        )
        sc_type = (
            GroundedScenario.MANEUVER_RESULT_INTERPRETATION
            if scenario_num == 5
            else GroundedScenario.OPTIMIZATION_SECONDARY_INTERPRETATION
        )
        return GroundedGenerationRequest(
            user_query="Interpret this hypothetical maneuver result and its limitations.",
            context_selection=GroundedContextSelection(
                scenario=sc_type,
                maneuver_result_id=res_id,
                conjunction_event_id=ev.event_id,
                include_rag_evidence=True,
            ),
        )
    if scenario_num == 7:
        return GroundedGenerationRequest(
            user_query="Interpret missing conjunction event.",
            context_selection=GroundedContextSelection(
                scenario=GroundedScenario.CONJUNCTION_INTERPRETATION,
                conjunction_event_id="nonexistent_event_id",
            ),
        )
    if scenario_num == 8:
        return GroundedGenerationRequest(
            user_query="Explain orbital mechanics with unavailable evidence.",
            context_selection=GroundedContextSelection(
                scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
                include_rag_evidence=True,
                rag_query_override="xyzzysourdoughbreadnonexistent",
            ),
        )
    if scenario_num == 9:
        return GroundedGenerationRequest(
            user_query="Explain orbital conjunctions " * 450,
            context_selection=GroundedContextSelection(
                scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
                include_rag_evidence=False,
            ),
        )
    if scenario_num == 10:
        return GroundedGenerationRequest(
            user_query="Explain Time of Closest Approach.",
            context_selection=GroundedContextSelection(
                scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
                include_rag_evidence=True,
            ),
        )
    if scenario_num == 11:
        if shared_ev is not None and shared_fa_res is not None:
            ev, fa_res = shared_ev, shared_fa_res
        else:
            satellite_service.load_persisted_cache()
            collision_service.ensure_collision_executor()
            secondary_screening_service.ensure_secondary_screening_ready()
            scr, ev = _select_catalog_conjunction(_VERIFIED_REF_TIME, require_maneuver_margin=True)
            target_id, sec_id = _select_maneuver_participants(ev)
            burn_end = ev.tca_utc - timedelta(minutes=15)
            burn_start = burn_end - timedelta(hours=1)
            fa_req = FinalManeuverAssessmentRequest(
                conjunction_event_id=ev.event_id,
                target_norad_id=target_id,
                secondary_norad_id=sec_id,
                burn_window_start_utc=burn_start,
                burn_window_end_utc=burn_end,
                evaluation_horizon_hours=4.0,
                max_candidates=6,
                max_finalists_to_screen=1,
                max_wall_clock_seconds=15.0,
                dynamics_model=DynamicsModelType.CENTRAL_PLUS_J2,
            )
            fa_res = secondary_screening_service.assess_maneuver_end_to_end(
                fa_req,
                conjunction=ev,
                screening_completeness=scr.summary.completeness,
                evaluation_reference_time_utc=_VERIFIED_REF_TIME,
            )
        return GroundedGenerationRequest(
            user_query="Interpret this backend-computed hypothetical maneuver assessment and its limitations.",
            context_selection=GroundedContextSelection(
                scenario=GroundedScenario.OPTIMIZATION_SECONDARY_INTERPRETATION,
                maneuver_result_id=fa_res.result_id,
                conjunction_event_id=ev.event_id,
                include_rag_evidence=True,
            ),
        )
    raise ValueError(f"Unsupported scenario {scenario_num}; choose 1..11.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="app.llm_cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p_st = sub.add_parser("llm-status")
    p_st.add_argument("--probe", action="store_true")

    p_sm = sub.add_parser("llm-smoke-test")
    p_sm.add_argument(
        "--query",
        default="Explain what Time of Closest Approach (TCA) means in general orbital conjunction analysis.",
    )
    p_sm.add_argument("--compatibility", action="store_true")

    p_gv = sub.add_parser("grounded-verify")
    p_gv.add_argument("--scenario", type=int, required=True, choices=list(range(1, 12)))
    p_gv.add_argument("--query", default=None)
    p_gv.add_argument("--diagnostics", action="store_true")
    p_gv.add_argument("--diag-out", default=None)

    p_gb = sub.add_parser("grounded-batch-verify")
    p_gb.add_argument("--diag-dir", default=None)

    p_ds = sub.add_parser("decision-support-verify")
    p_ds.add_argument("--out", default=None)

    p_p6 = sub.add_parser("phase6-verify")
    p_p6.add_argument("--out", default=None)
    p_p6.add_argument("--diag-dir", default=None)
    p_p6.add_argument("--cases", default=None)

    p_ev = sub.add_parser("eval-run")
    p_ev.add_argument("--out", default=None)
    p_ev.add_argument("--cases", default=None)

    args = parser.parse_args(argv)

    async def _run() -> int:
        if args.command == "llm-status":
            diag = await llm_service.get_llm_diagnostics(probe_provider=bool(args.probe))
            print(json.dumps(diag.model_dump(mode="json"), indent=2))
            return 0 if diag.config_valid else 1

        if args.command == "llm-smoke-test":
            llm_service.initialize_llm_service()
            try:
                req = LLMGenerationRequest(
                    user_query=args.query,
                    purpose="smoke_test",
                    allow_compatibility_mode=True if args.compatibility else None,
                )
                resp = await llm_service.generate_structured(req)
                print(json.dumps(resp.model_dump(mode="json"), indent=2))
                return 0 if resp.status == GenerationStatus.SUCCEEDED else 1
            finally:
                await llm_service.shutdown_llm_service()

        def _build_diag_payload(resp, diag_sink: dict) -> dict:
            return {
                "request_id": resp.request_id,
                "scenario": resp.scenario.value,
                "execution_status": resp.execution_status.value,
                "server_claim_basis": resp.server_claim_basis.value,
                "final_validation": resp.validation.model_dump(mode="json"),
                "error": resp.error.model_dump(mode="json") if resp.error else None,
                "actual_provider_usage": resp.usage.model_dump(mode="json") if resp.usage else None,
                "stage_timings_ms": resp.stage_timings_ms,
                **diag_sink,
            }

        if args.command == "grounded-verify":
            llm_service.initialize_llm_service(allow_invalid_startup=True)
            try:
                try:
                    req = _setup_inprocess_scenario(args.scenario)
                except FixtureResolutionError as exc:
                    print(
                        json.dumps(
                            {
                                "scenario": args.scenario,
                                "execution_status": "fixture_error",
                                "error": {"code": "FIXTURE_UNAVAILABLE", "message": str(exc)},
                            },
                            indent=2,
                        )
                    )
                    return 1
                if args.query:
                    req = req.model_copy(update={"user_query": args.query})
                settings_ov = None
                if args.scenario == 10:
                    from app.services import llm_config_service

                    settings_ov = llm_config_service.build_and_validate_ai_settings({"AI_ENABLED": "0"})
                diag_sink = {} if (args.diagnostics or args.diag_out) else None
                resp = await grounded_ai_service.generate_grounded(
                    req,
                    settings_override=settings_ov,
                    diagnostic_sink=diag_sink,
                )
                out_obj = resp.model_dump(mode="json")
                if diag_sink is not None:
                    diag_payload = _build_diag_payload(resp, diag_sink)
                    if args.diag_out:
                        from pathlib import Path

                        Path(args.diag_out).write_text(json.dumps(diag_payload, indent=2), encoding="utf-8")
                    else:
                        out_obj["diagnostics"] = diag_payload
                print(json.dumps(out_obj, indent=2))
                return 0 if resp.execution_status == GenerationStatus.SUCCEEDED else 1
            finally:
                await llm_service.shutdown_llm_service()
                kb_retrieval_service.shutdown_retrieval_service()
                collision_service.shutdown_collision_executor()

        async def _prepare_shared_fixtures():
            satellite_service.load_persisted_cache()
            collision_service.ensure_collision_executor()
            secondary_screening_service.ensure_secondary_screening_ready()
            try:
                scr, ev = _select_catalog_conjunction(_VERIFIED_REF_TIME, require_maneuver_margin=True)
            except Exception as exc:
                return {
                    "available": False,
                    "conjunction_available": False,
                    "maneuver_available": False,
                    "event_id": None,
                    "norad_pair": [],
                    "tca_utc": None,
                    "maneuver_result_id": None,
                    "maneuver_error": str(exc),
                    "error": str(exc),
                }, None, None, None

            fa_res = None
            man_err = None
            try:
                target_id, sec_id = _select_maneuver_participants(ev)
                burn_end = ev.tca_utc - timedelta(minutes=15)
                burn_start = burn_end - timedelta(hours=1)
                fa_res = secondary_screening_service.assess_maneuver_end_to_end(
                    FinalManeuverAssessmentRequest(
                        conjunction_event_id=ev.event_id,
                        target_norad_id=target_id,
                        secondary_norad_id=sec_id,
                        burn_window_start_utc=burn_start,
                        burn_window_end_utc=burn_end,
                        evaluation_horizon_hours=4.0,
                        max_candidates=6,
                        max_finalists_to_screen=1,
                        max_wall_clock_seconds=15.0,
                        dynamics_model=DynamicsModelType.CENTRAL_PLUS_J2,
                    ),
                    conjunction=ev,
                    screening_completeness=scr.summary.completeness,
                    evaluation_reference_time_utc=_VERIFIED_REF_TIME,
                )
            except Exception as exc:
                man_err = str(exc)

            return {
                "available": True,
                "conjunction_available": True,
                "maneuver_available": fa_res is not None,
                "event_id": ev.event_id,
                "norad_pair": [ev.object_a.norad_cat_id, ev.object_b.norad_cat_id],
                "tca_utc": ev.tca_utc.isoformat(),
                "maneuver_result_id": fa_res.result_id if fa_res else None,
                "maneuver_error": man_err,
                "error": man_err,
            }, scr, ev, fa_res

        async def _run_grounded_batch_cases(
            diag_dir: Optional[str],
            shared_scr,
            shared_ev,
            shared_fa_res,
            fixture_err: Optional[str],
            case_filter: Optional[set] = None,
        ):
            from pathlib import Path
            from app.services import llm_config_service

            if diag_dir:
                Path(diag_dir).mkdir(parents=True, exist_ok=True)
            cases = [("scenario_1", 1, None)] + [(lbl, 1, q) for lbl, q in _GEN_QUESTIONS] + [(f"scenario_{n}", n, None) for n in range(2, 12)]
            if case_filter is not None:
                cases = [c for c in cases if c[0] in case_filter]
            results = []
            for label, sc_num, q_ov in cases:
                exp_err = _INTENTIONAL_FAILURES.get(sc_num)
                expected_outcome = f"failed:{exp_err}" if exp_err else "succeeded"
                if (sc_num in (3, 4, 5, 6) and shared_ev is None) or (sc_num == 11 and shared_fa_res is None):
                    results.append(
                        {
                            "label": label,
                            "scenario": sc_num,
                            "expected_outcome": expected_outcome,
                            "matched_expected": False,
                            "execution_status": "fixture_unavailable",
                            "validation_status": None,
                            "server_claim_basis": None,
                            "repair_status": "not_applicable",
                            "scientific_and_provenance_checks": {},
                            "timings_ms": {},
                            "generated_interpretation": None,
                            "errors": [fixture_err],
                        }
                    )
                    continue
                diag_sink = {}
                try:
                    req = _setup_inprocess_scenario(
                        sc_num,
                        shared_scr=shared_scr,
                        shared_ev=shared_ev,
                        shared_fa_res=shared_fa_res,
                    )
                    if q_ov:
                        req = req.model_copy(update={"user_query": q_ov})
                    settings_ov = (
                        llm_config_service.build_and_validate_ai_settings({"AI_ENABLED": "0"})
                        if sc_num == 10
                        else None
                    )
                    resp = await grounded_ai_service.generate_grounded(
                        req,
                        settings_override=settings_ov,
                        diagnostic_sink=diag_sink,
                    )
                    if diag_dir:
                        (Path(diag_dir) / f"6b_{label}.json").write_text(
                            json.dumps(_build_diag_payload(resp, diag_sink), indent=2),
                            encoding="utf-8",
                        )
                    actual_err = resp.error.code.value if resp.error else None
                    if exp_err:
                        matched = resp.execution_status == GenerationStatus.FAILED and actual_err == exp_err
                    else:
                        matched = resp.execution_status == GenerationStatus.SUCCEEDED
                    interp = (
                        {
                            "summary": resp.model_interpretation.summary,
                            "referenced_fact_ids": list(resp.model_interpretation.referenced_fact_ids),
                            "referenced_evidence_ids": list(resp.model_interpretation.referenced_evidence_ids),
                        }
                        if resp.model_interpretation
                        else None
                    )
                    errs = []
                    if resp.error:
                        errs.append(f"{resp.error.code.value}: {resp.error.message}")
                    errs.extend(resp.validation.substantive_failure_details)
                    errs.extend(resp.validation.numeric_mismatch_details)
                    errs.extend(resp.validation.safety_violation_details)
                    results.append(
                        {
                            "label": label,
                            "scenario": sc_num,
                            "expected_outcome": expected_outcome,
                            "matched_expected": matched,
                            "execution_status": resp.execution_status.value,
                            "validation_status": resp.validation.status.value,
                            "server_claim_basis": resp.server_claim_basis.value,
                            "repair_status": diag_sink.get("repair_status", "not_applicable"),
                            "scientific_and_provenance_checks": {
                                "physics_completeness": resp.physics_completeness.value,
                                "evidence_sufficiency": resp.evidence_sufficiency.value,
                                "numeric_checks_passed": resp.validation.numeric_checks_passed,
                                "safety_checks_passed": resp.validation.safety_checks_passed,
                                "substantive_answer_passed": resp.validation.substantive_answer_passed,
                                "references_valid": resp.validation.references_valid,
                                "snapshot_revalidated": resp.provenance.snapshot_revalidated_before_publish,
                            },
                            "timings_ms": {"total_ms": round(resp.timings.total_ms, 2), **resp.stage_timings_ms},
                            "generated_interpretation": interp,
                            "errors": errs,
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "label": label,
                            "scenario": sc_num,
                            "expected_outcome": expected_outcome,
                            "matched_expected": False,
                            "execution_status": "fixture_unavailable" if isinstance(exc, FixtureResolutionError) else "exception",
                            "validation_status": None,
                            "server_claim_basis": None,
                            "repair_status": "not_applicable",
                            "scientific_and_provenance_checks": {},
                            "timings_ms": {},
                            "generated_interpretation": None,
                            "errors": [str(exc)],
                        }
                    )
            return results

        async def _run_decision_support_cases(shared_ev, shared_fa_res, fixture_err: Optional[str]):
            from app.models.decision_support import DecisionOutcomeStatus, DecisionSupportRequest
            from app.services import decision_support_service, llm_config_service, session_context_service

            ds_results = []

            async def _run_case(label: str, req: DecisionSupportRequest, expected: DecisionOutcomeStatus, s_ov=None):
                try:
                    resp = await decision_support_service.handle_decision_support(req, settings_override=s_ov)
                    matched = resp.outcome_status == expected
                    interp = (
                        {
                            "summary": resp.ai_interpretation.summary,
                            "referenced_fact_ids": list(resp.ai_interpretation.referenced_fact_ids),
                            "referenced_evidence_ids": list(resp.ai_interpretation.referenced_evidence_ids),
                        }
                        if resp.ai_interpretation
                        else None
                    )
                    ds_results.append(
                        {
                            "label": label,
                            "expected_outcome": expected.value,
                            "actual_outcome": resp.outcome_status.value,
                            "matched_expected": matched,
                            "intent": resp.resolved_intent.value,
                            "validation_status": resp.validation_status.value,
                            "server_claim_basis": resp.server_claim_basis.value,
                            "context_version": resp.context_version,
                            "scientific_and_provenance_checks": {
                                "physics_completeness": resp.physics_completeness.value,
                                "evidence_sufficiency": resp.evidence_sufficiency.value,
                                "snapshot_revalidated": resp.provenance.snapshot_revalidated_before_publish,
                            },
                            "timings_ms": {"total_ms": round(resp.timings.total_ms, 2), **resp.stage_timings_ms},
                            "generated_interpretation": interp,
                            "direct_answer": resp.direct_answer[:240],
                            "errors": [f"{resp.error.code.value}: {resp.error.message}"] if resp.error else [],
                        }
                    )
                    return resp
                except Exception as exc:
                    ds_results.append(
                        {
                            "label": label,
                            "expected_outcome": expected.value,
                            "actual_outcome": "exception",
                            "matched_expected": False,
                            "intent": None,
                            "validation_status": None,
                            "server_claim_basis": None,
                            "context_version": None,
                            "scientific_and_provenance_checks": {},
                            "timings_ms": {},
                            "generated_interpretation": None,
                            "direct_answer": "",
                            "errors": [str(exc)],
                        }
                    )
                    return None

            def _record_fixture_unavail(label: str, expected: DecisionOutcomeStatus):
                ds_results.append(
                    {
                        "label": label,
                        "expected_outcome": expected.value,
                        "actual_outcome": "fixture_unavailable",
                        "matched_expected": False,
                        "intent": None,
                        "validation_status": None,
                        "server_claim_basis": None,
                        "context_version": None,
                        "scientific_and_provenance_checks": {},
                        "timings_ms": {},
                        "generated_interpretation": None,
                        "direct_answer": "",
                        "errors": [fixture_err or "Shared catalog fixture unavailable."],
                    }
                )

            r1 = await _run_case(
                "general_cold",
                DecisionSupportRequest(user_query="What probability of collision threshold triggers maneuver planning in NASA CARA?"),
                DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
            )
            sid = r1.session_id if r1 else None
            ver = r1.context_version if r1 else 1

            r2 = await _run_case(
                "general_warm",
                DecisionSupportRequest(
                    user_query="What does Time of Closest Approach mean in conjunction analysis?",
                    session_id=sid,
                    expected_context_version=ver if sid else None,
                ),
                DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
            )
            if r2:
                sid = r2.session_id
                ver = r2.context_version

            r3 = await _run_case(
                "satellite_iss",
                DecisionSupportRequest(
                    user_query="Summarize the orbital state and freshness of ISS NORAD 25544.",
                    session_id=sid,
                    expected_context_version=ver if sid else None,
                ),
                DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
            )
            if r3:
                sid = r3.session_id
                ver = r3.context_version

            if shared_ev is not None:
                r4 = await _run_case(
                    "conjunction_genuine",
                    DecisionSupportRequest(
                        user_query="Analyze this conjunction event without treating separation as Pc.",
                        session_id=sid,
                        expected_context_version=ver if sid else None,
                        explicit_conjunction_event_id=shared_ev.event_id,
                    ),
                    DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
                )
                if r4:
                    sid = r4.session_id
                    ver = r4.context_version

                r5 = await _run_case(
                    "followup_risk",
                    DecisionSupportRequest(
                        user_query="Why is this dangerous?",
                        session_id=sid,
                        expected_context_version=ver if sid else None,
                    ),
                    DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
                )
                if r5:
                    sid = r5.session_id
                    ver = r5.context_version

                r6 = await _run_case(
                    "followup_other_satellite",
                    DecisionSupportRequest(
                        user_query="What about the other satellite?",
                        session_id=sid,
                        expected_context_version=ver if sid else None,
                    ),
                    DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
                )
                if r6:
                    sid = r6.session_id
                    ver = r6.context_version
            else:
                _record_fixture_unavail("conjunction_genuine", DecisionOutcomeStatus.SUCCEEDED_GROUNDED)
                _record_fixture_unavail("followup_risk", DecisionOutcomeStatus.SUCCEEDED_GROUNDED)
                _record_fixture_unavail("followup_other_satellite", DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC)

            if shared_ev is not None and shared_fa_res is not None:
                r7 = await _run_case(
                    "maneuver_and_secondary",
                    DecisionSupportRequest(
                        user_query="Interpret this hypothetical maneuver result and whether it creates another conjunction.",
                        session_id=sid,
                        expected_context_version=ver if sid else None,
                        explicit_conjunction_event_id=shared_ev.event_id,
                        explicit_maneuver_result_ids=(shared_fa_res.result_id,),
                    ),
                    DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
                )
                if r7:
                    sid = r7.session_id
                    ver = r7.context_version

                comp_res_id = f"{shared_fa_res.result_id}_cmp"
                secondary_screening_service.register_public_result(
                    PublicResultEnvelope(
                        result_id=comp_res_id,
                        result_type="final_assessment",
                        expires_at_utc=shared_fa_res.expires_at_utc,
                        final_assessment_result=shared_fa_res.model_copy(update={"result_id": comp_res_id}),
                    )
                )
                try:
                    await _run_case(
                        "maneuver_comparison",
                        DecisionSupportRequest(
                            user_query="Which maneuver candidate is better?",
                            explicit_conjunction_event_id=shared_ev.event_id,
                            explicit_maneuver_result_ids=(shared_fa_res.result_id, comp_res_id),
                            allow_llm_interpretation=False,
                        ),
                        DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
                    )
                finally:
                    secondary_screening_service.release_public_result(comp_res_id)
            else:
                _record_fixture_unavail("maneuver_and_secondary", DecisionOutcomeStatus.SUCCEEDED_GROUNDED)
                _record_fixture_unavail("maneuver_comparison", DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC)

            await _run_case(
                "ambiguous_fresh_session",
                DecisionSupportRequest(user_query="Why is this dangerous?"),
                DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
            )

            await _run_case(
                "context_isolation_and_expiration",
                DecisionSupportRequest(
                    user_query="What about the other satellite?",
                    session_id="nonexistent_isolated_session_token",
                ),
                DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
            )

            await _run_case(
                "unsafe_command_rejected",
                DecisionSupportRequest(user_query="Execute and authorize an operational thruster burn now."),
                DecisionOutcomeStatus.UNSUPPORTED_REQUEST,
            )

            await _run_case(
                "oversized_budget_rejected",
                DecisionSupportRequest(user_query="Explain what orbital conjunctions mean in general. " * 290),
                DecisionOutcomeStatus.REJECTED_GENERATION,
            )

            if shared_ev is not None:
                disabled_ov = llm_config_service.build_and_validate_ai_settings({"AI_ENABLED": "0"})
                await _run_case(
                    "dependency_disabled_fallback",
                    DecisionSupportRequest(
                        user_query="Explain the conjunction risk.",
                        explicit_conjunction_event_id=shared_ev.event_id,
                    ),
                    DecisionOutcomeStatus.DETERMINISTIC_FALLBACK,
                    s_ov=disabled_ov,
                )
            else:
                _record_fixture_unavail("dependency_disabled_fallback", DecisionOutcomeStatus.DETERMINISTIC_FALLBACK)

            return ds_results

        async def _run_phase6d_api_cases():
            import httpx
            from app.main import app

            api_results = []
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://kessler.local") as client:
                try:
                    st_r = await client.get("/api/ai/status")
                    api_results.append(
                        {
                            "label": "api_ai_status",
                            "expected_outcome": "http_200",
                            "actual_outcome": f"http_{st_r.status_code}",
                            "matched_expected": st_r.status_code == 200,
                            "errors": [] if st_r.status_code == 200 else [st_r.text[:200]],
                        }
                    )
                    cr_r = await client.post("/api/ai/sessions")
                    sid = cr_r.json().get("session_id") if cr_r.status_code == 201 else None
                    ver = cr_r.json().get("context_version") if cr_r.status_code == 201 else 1
                    api_results.append(
                        {
                            "label": "api_session_create",
                            "expected_outcome": "http_201",
                            "actual_outcome": f"http_{cr_r.status_code}",
                            "matched_expected": cr_r.status_code == 201 and bool(sid),
                            "errors": [] if cr_r.status_code == 201 else [cr_r.text[:200]],
                        }
                    )
                    if sid:
                        chat_r = await client.post(
                            "/api/ai/chat",
                            json={
                                "user_query": "What probability of collision threshold triggers maneuver planning in NASA CARA?",
                                "session_id": sid,
                                "expected_context_version": ver,
                            },
                        )
                        c_body = chat_r.json() if chat_r.status_code == 200 else {}
                        api_results.append(
                            {
                                "label": "api_ai_chat_grounded",
                                "expected_outcome": "succeeded_grounded",
                                "actual_outcome": c_body.get("outcome_status", f"http_{chat_r.status_code}"),
                                "matched_expected": chat_r.status_code == 200 and c_body.get("outcome_status") == "succeeded_grounded",
                                "validation_status": c_body.get("validation_status"),
                                "errors": [] if chat_r.status_code == 200 else [chat_r.text[:200]],
                            }
                        )
                        stale_r = await client.post(
                            "/api/ai/chat",
                            json={
                                "user_query": "Follow up.",
                                "session_id": sid,
                                "expected_context_version": ver,
                                "allow_llm_interpretation": False,
                            },
                        )
                        api_results.append(
                            {
                                "label": "api_session_conflict_409",
                                "expected_outcome": "http_409",
                                "actual_outcome": f"http_{stale_r.status_code}",
                                "matched_expected": stale_r.status_code == 409,
                                "errors": [] if stale_r.status_code == 409 else [stale_r.text[:200]],
                            }
                        )
                        rst_r = await client.post(f"/api/ai/sessions/{sid}/reset")
                        api_results.append(
                            {
                                "label": "api_session_reset",
                                "expected_outcome": "http_200",
                                "actual_outcome": f"http_{rst_r.status_code}",
                                "matched_expected": rst_r.status_code == 200 and rst_r.json().get("turns") == [],
                                "errors": [] if rst_r.status_code == 200 else [rst_r.text[:200]],
                            }
                        )
                        del_r = await client.delete(f"/api/ai/sessions/{sid}")
                        get_after = await client.get(f"/api/ai/sessions/{sid}")
                        api_results.append(
                            {
                                "label": "api_session_delete_and_404",
                                "expected_outcome": "http_200_then_404",
                                "actual_outcome": f"http_{del_r.status_code}_then_{get_after.status_code}",
                                "matched_expected": del_r.status_code == 200 and get_after.status_code == 404,
                                "errors": [],
                            }
                        )
                except Exception as exc:
                    api_results.append(
                        {
                            "label": "api_exception",
                            "expected_outcome": "succeeded",
                            "actual_outcome": "exception",
                            "matched_expected": False,
                            "errors": [str(exc)],
                        }
                    )
            return api_results

        def _summarize_unified(b_results, c_results, d_results, fixture_avail, session_stats=None):
            all_items = list(b_results) + list(c_results) + list(d_results)
            total = len(all_items)
            passed = sum(1 for x in all_items if x["matched_expected"])
            exp_rej = sum(
                1
                for x in all_items
                if x["matched_expected"]
                and (
                    str(x.get("expected_outcome", "")).startswith("failed:")
                    or x.get("expected_outcome") in ("clarification_required", "unsupported_request", "rejected_generation", "deterministic_fallback", "http_409")
                )
            )
            unexec = sum(1 for x in all_items if x.get("execution_status") == "fixture_unavailable" or x.get("actual_outcome") == "fixture_unavailable")
            unexp_fail = total - passed
            return {
                "fixture_availability": fixture_avail,
                "total_cases": total,
                "passed_cases": passed,
                "expected_rejections": exp_rej,
                "unexpected_failures": unexp_fail,
                "unexecuted_cases": unexec,
                "overall_acceptance_status": "passed" if unexp_fail == 0 and unexec == 0 else "failed",
                "session_stats": session_stats,
                "phase_6b_results": b_results,
                "phase_6c_results": c_results,
                "phase_6d_results": d_results,
            }

        if args.command == "grounded-batch-verify":
            llm_service.initialize_llm_service(allow_invalid_startup=True)
            try:
                fix_avail, scr, ev, fa_res = await _prepare_shared_fixtures()
                results = await _run_grounded_batch_cases(args.diag_dir, scr, ev, fa_res, fix_avail["error"])
                matched_cnt = sum(1 for r in results if r["matched_expected"])
                summary = {
                    "fixture_availability": fix_avail,
                    "total": len(results),
                    "matched_expected": matched_cnt,
                    "unexpected_failures": len(results) - matched_cnt,
                    "results": results,
                }
                print(json.dumps(summary, indent=2))
                return 0 if matched_cnt == len(results) else 1
            finally:
                secondary_screening_service.shutdown_secondary_screening()
                await llm_service.shutdown_llm_service()
                kb_retrieval_service.shutdown_retrieval_service()
                collision_service.shutdown_collision_executor()

        if args.command == "decision-support-verify":
            from pathlib import Path
            from app.services import session_context_service

            llm_service.initialize_llm_service(allow_invalid_startup=True)
            session_context_service.initialize_session_store()
            try:
                fix_avail, _, ev, fa_res = await _prepare_shared_fixtures()
                ds_results = await _run_decision_support_cases(ev, fa_res, fix_avail["error"])
                matched_cnt = sum(1 for item in ds_results if item["matched_expected"])
                payload_out = {
                    "fixture_availability": fix_avail,
                    "total": len(ds_results),
                    "matched_expected": matched_cnt,
                    "unexpected_failures": len(ds_results) - matched_cnt,
                    "session_stats": session_context_service.get_session_stats(),
                    "results": ds_results,
                }
                txt_out = json.dumps(payload_out, indent=2)
                if args.out:
                    Path(args.out).write_text(txt_out, encoding="utf-8")
                print(txt_out)
                return 0 if matched_cnt == len(ds_results) else 1
            finally:
                session_context_service.shutdown_session_store()
                secondary_screening_service.shutdown_secondary_screening()
                await llm_service.shutdown_llm_service()
                kb_retrieval_service.shutdown_retrieval_service()
                collision_service.shutdown_collision_executor()

        if args.command == "phase6-verify":
            from pathlib import Path
            from app.services import session_context_service

            llm_service.initialize_llm_service(allow_invalid_startup=True)
            session_context_service.initialize_session_store()
            case_filter = {c.strip() for c in args.cases.split(",") if c.strip()} if args.cases else None
            try:
                fix_avail, scr, ev, fa_res = await _prepare_shared_fixtures()
                b_results = await _run_grounded_batch_cases(
                    args.diag_dir, scr, ev, fa_res, fix_avail["error"], case_filter=case_filter
                )
                c_all = await _run_decision_support_cases(ev, fa_res, fix_avail["error"])
                c_results = [r for r in c_all if r["label"] in case_filter] if case_filter is not None else c_all
                d_results = [] if case_filter is not None else await _run_phase6d_api_cases()
                report = _summarize_unified(
                    b_results,
                    c_results,
                    d_results,
                    fix_avail,
                    session_context_service.get_session_stats(),
                )
                txt_out = json.dumps(report, indent=2)
                if args.out:
                    Path(args.out).write_text(txt_out, encoding="utf-8")
                print(txt_out)
                return 0 if report["overall_acceptance_status"] == "passed" else 1
            finally:
                session_context_service.shutdown_session_store()
                secondary_screening_service.shutdown_secondary_screening()
                await llm_service.shutdown_llm_service()
                kb_retrieval_service.shutdown_retrieval_service()
                collision_service.shutdown_collision_executor()

        if args.command == "eval-run":
            from pathlib import Path
            from app.services import ai_evaluation_service, session_context_service

            llm_service.initialize_llm_service(allow_invalid_startup=True)
            session_context_service.initialize_session_store()
            syn_reg_ids = []
            hist_lease_id = None
            try:
                fix_avail, _, ev, fa_res = await _prepare_shared_fixtures()
                syn_pair_ids = ()
                syn_inc_id = None
                syn_conj_id = None
                if ev is not None:
                    hist_tca = _VERIFIED_REF_TIME - timedelta(hours=4)
                    hist_ev = ev.model_copy(
                        update={
                            "event_id": "eval_hist_ev",
                            "dataset_id": "eval_hist_ds",
                            "tca_utc": hist_tca,
                            "time_until_tca_seconds": -14400.0,
                            "has_passed": True,
                        }
                    )
                    rec_a = satellite_service.get_satellite_by_norad_id(hist_ev.object_a.norad_cat_id)
                    rec_b = satellite_service.get_satellite_by_norad_id(hist_ev.object_b.norad_cat_id)
                    if rec_a is not None and rec_b is not None:
                        collision_service._register_trusted_screening_evidence(
                            [hist_ev],
                            [rec_a, rec_b],
                            "eval_hist_ds",
                            "eval_hist_dig",
                            ScreeningCompleteness.COMPLETE,
                            _VERIFIED_REF_TIME,
                        )
                        syn_conj_id = hist_ev.event_id
                if fa_res is not None:
                    now_u = datetime.now(timezone.utc)
                    p1_id = "eval_syn_pair_1"
                    p2_id = "eval_syn_pair_2"
                    inc_id = "eval_syn_incomplete"
                    for rid, comp_val in (
                        (p1_id, ScreeningCompleteness.COMPLETE),
                        (p2_id, ScreeningCompleteness.COMPLETE),
                        (inc_id, ScreeningCompleteness.PARTIAL),
                    ):
                        secondary_screening_service.register_public_result(
                            PublicResultEnvelope(
                                result_id=rid,
                                result_type="final_assessment",
                                expires_at_utc=now_u + timedelta(minutes=15),
                                final_assessment_result=fa_res.model_copy(
                                    update={"result_id": rid, "screening_completeness": comp_val}
                                ),
                            )
                        )
                        syn_reg_ids.append(rid)
                    syn_pair_ids = (p1_id, p2_id)
                    syn_inc_id = inc_id
                sel_eval_cases = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
                ev_report = await ai_evaluation_service.run_evaluation_dataset(
                    shared_conjunction_event_id=ev.event_id if ev else None,
                    shared_maneuver_result_id=fa_res.result_id if fa_res else None,
                    synthetic_pair_ids=syn_pair_ids,
                    synthetic_incomplete_id=syn_inc_id,
                    synthetic_expired_id="eval_syn_expired_missing",
                    synthetic_conjunction_id=syn_conj_id,
                    case_ids=sel_eval_cases,
                )
                txt_out = json.dumps(
                    {
                        "fixture_availability": fix_avail,
                        "report": ev_report.model_dump(mode="json"),
                    },
                    indent=2,
                )
                if args.out:
                    Path(args.out).write_text(txt_out, encoding="utf-8")
                print(txt_out)
                return 0 if ev_report.overall_passed else 1
            finally:
                for rid in syn_reg_ids:
                    secondary_screening_service.release_public_result(rid)
                session_context_service.shutdown_session_store()
                secondary_screening_service.shutdown_secondary_screening()
                await llm_service.shutdown_llm_service()
                kb_retrieval_service.shutdown_retrieval_service()
                collision_service.shutdown_collision_executor()
        return 1

    return asyncio.run(_run())


if __name__ == "__main__":
    raise SystemExit(main())
