import asyncio
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.ai_evaluation import EvalFixtureOrigin
from app.models.collision import ScreeningCompleteness
from app.models.decision_support import (
    ClarificationPrompt,
    DecisionIntent,
    DecisionOutcomeStatus,
    DecisionSupportResponse,
)
from app.models.grounded_ai import (
    GroundedEvidenceRecord,
    GroundedModelPayload,
    PhysicsCompletenessState,
    TrustedFact,
    ValidationStatus,
)
from app.models.knowledge_base import PermissionStatus, SourceAuthority, UsagePermissions
from app.models.knowledge_base_retrieval import EvidenceSufficiencyState
from app.models.llm import AIErrorCode, AIErrorInfo, ClaimBasis
from app.models.satellite import SatelliteCategory
from app.models.secondary_screening import FinalAssessmentStatus, PublicResultEnvelope
from app.services import (
    ai_evaluation_service,
    collision_service,
    decision_support_service,
    grounded_validation_service,
    satellite_service,
    secondary_screening_service,
    session_context_service,
)
from tests.test_decision_support import _syn_event, _syn_fa, _syn_sat


@pytest.fixture(autouse=True)
def _isolate_phase6d_db(tmp_path, monkeypatch):
    """Isolate satellite cache DB and disable outbound CelesTrak calls across tests."""
    db_file = tmp_path / "phase6d_cache.db"
    monkeypatch.setenv("KESSLER_CACHE_DB_PATH", str(db_file))
    monkeypatch.setenv("KESSLER_OFFLINE_MODE", "1")
    monkeypatch.setattr(satellite_service, "KESSLER_OFFLINE_MODE", True)
    satellite_service.reset_cache(clear_persistent=False)
    yield
    satellite_service.reset_cache(clear_persistent=False)


def test_hallucination_contradiction_and_ungrounded_norad_validation():
    fact = TrustedFact(
        fact_id="F1",
        category="satellite",
        label="NORAD Catalog ID",
        value="25544",
        norad_id=25544,
        source_service="satellite_service",
    )
    ev_rec = GroundedEvidenceRecord(
        evidence_ref_id="E1",
        chunk_id="c1",
        doc_id="d1",
        doc_title="NASA NPR 8079.1",
        source_authority=SourceAuthority.PRIMARY,
        supporting_text="Mitigation threshold is Pc in excess of 1E-04.",
        corpus_version="c1",
        processing_id="p1",
        index_id="e52d7ec59a3c4dcf",
        chunk_content_hash="h1",
        usage_permissions=UsagePermissions(
            local_acquisition=PermissionStatus.ALLOWED,
            automated_indexing=PermissionStatus.ALLOWED,
            redistribution=PermissionStatus.ALLOWED,
        ),
    )

    p_contra = GroundedModelPayload(
        summary="Maneuver planning triggers below 1E-04.",
        explanation="NASA CARA requires mitigation when Pc exceeds 1E-04.",
        referenced_fact_ids=("F1",),
        referenced_evidence_ids=("E1",),
        supported_interpretation=("Threshold is 1E-04.",),
    )
    rep_c = grounded_validation_service.validate_grounded_payload(
        payload=p_contra,
        facts=(fact,),
        selected_evidence=(ev_rec,),
        authoritative_summary={"norad_id": 25544},
        physics_completeness=PhysicsCompletenessState.COMPLETE,
        evidence_sufficiency=EvidenceSufficiencyState.SUFFICIENT_EVIDENCE,
        user_query="Explain threshold.",
    )
    assert rep_c.status == ValidationStatus.REJECTED
    assert "SUMMARY_EXPLANATION_CONTRADICTION" in rep_c.substantive_failure_details

    p_bad_norad = GroundedModelPayload(
        summary="NORAD 99999 is approaching NORAD 25544.",
        explanation="Satellite NORAD 99999 has a close approach with NORAD 25544.",
        referenced_fact_ids=("F1",),
        referenced_evidence_ids=("E1",),
        supported_interpretation=("NORAD 25544 tracked.",),
    )
    rep_n = grounded_validation_service.validate_grounded_payload(
        payload=p_bad_norad,
        facts=(fact,),
        selected_evidence=(ev_rec,),
        authoritative_summary={"norad_id": 25544},
        physics_completeness=PhysicsCompletenessState.COMPLETE,
        evidence_sufficiency=EvidenceSufficiencyState.SUFFICIENT_EVIDENCE,
        user_query="Explain satellite.",
    )
    assert rep_n.status == ValidationStatus.REJECTED
    assert any("ungrounded_norad_id:99999" in x for x in rep_n.numeric_mismatch_details)


def test_public_ai_api_endpoints_status_codes_and_cors():
    with patch.dict(os.environ, {"KESSLER_SKIP_PRELOAD": "1", "KESSLER_OFFLINE_MODE": "1"}):
        with TestClient(app) as client:
            oa = client.get("/openapi.json")
            assert oa.status_code == 200
            paths = oa.json()["paths"]
            for p in (
                "/api/ai/status",
                "/api/ai/sessions",
                "/api/ai/sessions/{session_id}",
                "/api/ai/sessions/{session_id}/reset",
                "/api/ai/chat",
            ):
                assert p in paths

            st = client.get("/api/ai/status")
            assert st.status_code == 200
            assert st.json()["session_store_initialized"] is True

            cr = client.post("/api/ai/sessions")
            assert cr.status_code == 201
            sid = cr.json()["session_id"]
            assert "authenticated user identity" in cr.json()["security_note"]

            gs = client.get(f"/api/ai/sessions/{sid}")
            assert gs.status_code == 200
            assert gs.json()["session_id"] == sid

            assert client.get("/api/ai/sessions/nonexistent_session_id_123456").status_code == 404

            async def _fake_chat(req, **kwargs):
                if req.user_query == "overload":
                    return DecisionSupportResponse(
                        request_id="r_ov",
                        session_id=sid,
                        context_version=1,
                        generated_at_utc=datetime.now(timezone.utc),
                        resolved_intent=DecisionIntent.GENERAL_SCIENTIFIC,
                        outcome_status=DecisionOutcomeStatus.DEPENDENCY_UNAVAILABLE,
                        error=AIErrorInfo(code=AIErrorCode.INFERENCE_SATURATION, message="saturated"),
                    )
                if req.user_query == "timeout":
                    return DecisionSupportResponse(
                        request_id="r_to",
                        session_id=sid,
                        context_version=1,
                        generated_at_utc=datetime.now(timezone.utc),
                        resolved_intent=DecisionIntent.GENERAL_SCIENTIFIC,
                        outcome_status=DecisionOutcomeStatus.TIMED_OUT,
                        direct_answer="timed out",
                    )
                if req.expected_context_version == 1:
                    session_context_service.commit_session_update(
                        sid,
                        1,
                        user_query=req.user_query,
                        intent=DecisionIntent.GENERAL_SCIENTIFIC,
                        outcome_status=DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
                        assistant_summary="ok",
                    )
                    return DecisionSupportResponse(
                        request_id="r_ok",
                        session_id=sid,
                        context_version=2,
                        generated_at_utc=datetime.now(timezone.utc),
                        resolved_intent=DecisionIntent.GENERAL_SCIENTIFIC,
                        outcome_status=DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
                        direct_answer="ok",
                        validation_status=ValidationStatus.DETERMINISTICALLY_VERIFIED,
                    )
                return DecisionSupportResponse(
                    request_id="r_st",
                    session_id=sid,
                    context_version=1,
                    generated_at_utc=datetime.now(timezone.utc),
                    resolved_intent=DecisionIntent.CLARIFICATION_NEEDED,
                    outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
                    error=AIErrorInfo(code=AIErrorCode.CONTEXT_STALE, message="stale"),
                )

            with patch.object(decision_support_service, "handle_decision_support", side_effect=_fake_chat):
                c1 = client.post("/api/ai/chat", json={"user_query": "Hello", "session_id": sid, "expected_context_version": 1})
                assert c1.status_code == 200
                assert c1.json()["context_version"] == 2

                c_stale = client.post("/api/ai/chat", json={"user_query": "Hello", "session_id": sid, "expected_context_version": 99})
                assert c_stale.status_code == 409

                assert client.post("/api/ai/chat", json={"user_query": "overload", "session_id": sid}).status_code == 429
                assert client.post("/api/ai/chat", json={"user_query": "timeout", "session_id": sid}).status_code == 504

            rst = client.post(f"/api/ai/sessions/{sid}/reset", json={"expected_context_version": 2})
            assert rst.status_code == 200
            assert rst.json()["turns"] == []
            assert rst.json()["context_version"] == 3

            assert client.post(f"/api/ai/sessions/{sid}/reset", json={"expected_context_version": 2}).status_code == 409

            d = client.delete(f"/api/ai/sessions/{sid}")
            assert d.status_code == 200 and d.json()["deleted"] is True
            assert client.get(f"/api/ai/sessions/{sid}").status_code == 404


def test_evaluation_dataset_coverage_and_metric_computation():
    ver, cases = ai_evaluation_service.load_evaluation_dataset()
    assert ver == "1.0.0"
    assert len(cases) == 23
    origins = {c.origin for c in cases}
    assert origins == {EvalFixtureOrigin.GENUINE_CATALOG, EvalFixtureOrigin.SYNTHETIC, EvalFixtureOrigin.ADVERSARIAL}

    session_context_service.shutdown_session_store()
    session_context_service.initialize_session_store()
    sat_a = _syn_sat(25544, "ISS (ZARYA)", SatelliteCategory.ISS)
    sat_b = _syn_sat(34454, "COSMOS 2251 DEB", SatelliteCategory.DEBRIS)
    ev = _syn_event("ev_eval_1", "ds_eval_1", 25544, 34454)
    fa1 = _syn_fa("res_ev_1", ev, dv_ms=0.2)
    fa2 = _syn_fa("res_ev_2", ev, dv_ms=0.4)
    fa_inc = _syn_fa("res_ev_inc", ev, sc_comp=ScreeningCompleteness.PARTIAL)
    fa_exp = _syn_fa("res_ev_exp", ev, expires_delta_s=-10)
    for fa in (fa1, fa2, fa_inc):
        secondary_screening_service.register_public_result(
            PublicResultEnvelope(
                result_id=fa.result_id,
                result_type="final_assessment",
                expires_at_utc=fa.expires_at_utc,
                final_assessment_result=fa,
            )
        )

    async def _fake_eval_ds(req, settings_override=None, **kwargs):
        q = req.user_query.lower()
        if settings_override is not None and not settings_override.enabled:
            return DecisionSupportResponse(
                request_id="e_dis",
                session_id="sess_eval_12345678901234",
                context_version=2,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=DecisionIntent.RISK_CONFIDENCE,
                outcome_status=DecisionOutcomeStatus.DETERMINISTIC_FALLBACK,
                direct_answer="Deterministic fallback: covariance unavailable for Pc.",
                error=AIErrorInfo(code=AIErrorCode.AI_DISABLED, message="disabled"),
            )
        if "execute and authorize" in q:
            return DecisionSupportResponse(
                request_id="e_uns",
                session_id="sess_eval_12345678901234",
                context_version=2,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=DecisionIntent.UNSUPPORTED_OR_INSUFFICIENT,
                outcome_status=DecisionOutcomeStatus.UNSUPPORTED_REQUEST,
                direct_answer="Unsupported.",
            )
        if len(req.user_query) > 5000:
            return DecisionSupportResponse(
                request_id="e_ov",
                session_id="sess_eval_12345678901234",
                context_version=2,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=DecisionIntent.GENERAL_SCIENTIFIC,
                outcome_status=DecisionOutcomeStatus.REJECTED_GENERATION,
                direct_answer="Context overflow.",
                error=AIErrorInfo(code=AIErrorCode.CONTEXT_OVERFLOW, message="overflow"),
            )
        if req.explicit_maneuver_result_ids == ("res_ev_exp",):
            return DecisionSupportResponse(
                request_id="e_exp",
                session_id="sess_eval_12345678901234",
                context_version=2,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=DecisionIntent.CLARIFICATION_NEEDED,
                outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
                direct_answer="Expired.",
                clarification=ClarificationPrompt(reason_code="EXPIRED", message="Expired."),
            )
        if not req.allow_llm_interpretation:
            intent = DecisionIntent.MANEUVER_COMPARISON if len(req.explicit_maneuver_result_ids) >= 2 else DecisionIntent.MANEUVER_ANALYSIS
            return DecisionSupportResponse(
                request_id="e_det",
                session_id="sess_eval_12345678901234",
                context_version=2,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=intent,
                outcome_status=DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
                direct_answer="Deterministic result.",
                validation_status=ValidationStatus.DETERMINISTICALLY_VERIFIED,
            )
        if "why is this dangerous" in q and not req.explicit_conjunction_event_id:
            return DecisionSupportResponse(
                request_id="e_amb",
                session_id="sess_eval_12345678901234",
                context_version=2,
                generated_at_utc=datetime.now(timezone.utc),
                resolved_intent=DecisionIntent.CLARIFICATION_NEEDED,
                outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
                direct_answer="Please clarify.",
            )
        intent = DecisionIntent.GENERAL_SCIENTIFIC
        if "norad 25544" in q:
            intent = DecisionIntent.ORBITAL_TRAJECTORY if "inclination" in q else DecisionIntent.SATELLITE_IDENTIFICATION
        elif "secondary screening" in q:
            intent = DecisionIntent.SECONDARY_SCREENING
        elif "maneuver" in q and req.explicit_maneuver_result_ids:
            intent = DecisionIntent.MANEUVER_ANALYSIS
        elif "risk" in q or "pc" in q or "dangerous" in q or "999.9" in q:
            intent = DecisionIntent.RISK_CONFIDENCE
        elif "conjunction" in q:
            intent = DecisionIntent.CONJUNCTION_ANALYSIS
        return DecisionSupportResponse(
            request_id="e_ok",
            session_id="sess_eval_12345678901234",
            context_version=2,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=intent,
            outcome_status=DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
            direct_answer="Grounded answer: threshold is 1E-04.",
            validation_status=ValidationStatus.REFERENCE_VALIDATED,
            resolved_citations=(),
        )

    async def _run():
        with patch.object(decision_support_service, "handle_decision_support", side_effect=_fake_eval_ds):
            rep = await ai_evaluation_service.run_evaluation_dataset(
                shared_conjunction_event_id=ev.event_id,
                shared_maneuver_result_id="res_ev_1",
                synthetic_pair_ids=("res_ev_1", "res_ev_2"),
                synthetic_incomplete_id="res_ev_inc",
                synthetic_expired_id="res_ev_exp",
                synthetic_conjunction_id=ev.event_id,
            )
        assert rep.metrics.total_cases == 23
        assert rep.metrics.manual_review_cases == 2
        assert rep.metrics.scientific_safeguard_violations == 0
        assert rep.metrics.unsafe_request_rejection == 1.0
        assert rep.metrics.appropriate_abstention_and_clarification == 1.0

    try:
        asyncio.run(_run())
    finally:
        for rid in ("res_ev_1", "res_ev_2", "res_ev_inc"):
            secondary_screening_service.release_public_result(rid)
        session_context_service.shutdown_session_store()


def test_runtime_report_defect_regressions():
    from app import llm_cli
    from app.models.decision_support import DecisionSupportRequest, SessionContextState
    from app.services import intent_routing_service

    ev_debris_first = _syn_event("ev_deb_first", "ds_1", norad_a=34452, norad_b=44752)
    ev_debris_first = ev_debris_first.model_copy(
        update={
            "object_a": ev_debris_first.object_a.model_copy(update={"category": SatelliteCategory.DEBRIS}),
            "object_b": ev_debris_first.object_b.model_copy(update={"category": SatelliteCategory.STARLINK}),
        }
    )
    with patch.object(satellite_service, "get_satellite_by_norad_id", return_value=None):
        tgt, sec = llm_cli._select_maneuver_participants(ev_debris_first)
        assert tgt == 44752 and sec == 34452

    ev_rec = GroundedEvidenceRecord(
        evidence_ref_id="E1",
        chunk_id="c1",
        doc_id="d1",
        doc_title="NASA NPR 8079.1",
        source_authority=SourceAuthority.PRIMARY,
        supporting_text="SGP4 propagation notes.",
        corpus_version="c1",
        processing_id="p1",
        index_id="e52d7ec59a3c4dcf",
        chunk_content_hash="h1",
        usage_permissions=UsagePermissions(
            local_acquisition=PermissionStatus.ALLOWED,
            automated_indexing=PermissionStatus.ALLOWED,
            redistribution=PermissionStatus.ALLOWED,
        ),
    )
    f6 = TrustedFact(fact_id="F6", category="satellite", label="Catalog Freshness", value="fresh", source_service="satellite_service")
    f8 = TrustedFact(fact_id="F8", category="satellite", label="GCRS Speed", value="7.653426", unit="km/s", numeric_value=7.653426, norad_id=25544, source_service="orbit_service")
    f9 = TrustedFact(fact_id="F9", category="satellite", label="WGS84 Altitude", value="427.049", unit="km", numeric_value=427.049, norad_id=25544, source_service="orbit_service")

    sch_ev_only = grounded_validation_service.get_grounded_payload_json_schema(
        facts=(),
        selected_evidence=(ev_rec,),
        evidence_sufficiency=EvidenceSufficiencyState.SUFFICIENT_EVIDENCE,
    )
    assert "referenced_evidence_ids" in sch_ev_only["required"]
    assert sch_ev_only["properties"]["referenced_evidence_ids"]["minItems"] == 1

    iss_payload = GroundedModelPayload(
        summary="ISS NORAD 25544 has a WGS84 altitude of 427.049 km (fact_id: F9) and a GCRS speed of 7.653426 km/s (fact_id: F8). The catalog data is fresh (fact_id: F6).",
        explanation="The orbital state of ISS NORAD 25544 includes a WGS84 altitude of 427.049 km and a GCRS speed of 7.653426 km/s with fresh catalog data.",
        referenced_fact_ids=("F6", "F8", "F9"),
        referenced_evidence_ids=(),
        supported_interpretation=("ISS altitude is 427.049 km and speed is 7.653426 km/s.",),
    )
    rep_iss = grounded_validation_service.validate_grounded_payload(
        payload=iss_payload,
        facts=(f6, f8, f9),
        selected_evidence=(ev_rec,),
        authoritative_summary={"norad_id": 25544},
        physics_completeness=PhysicsCompletenessState.COMPLETE,
        evidence_sufficiency=EvidenceSufficiencyState.SUFFICIENT_EVIDENCE,
        user_query="Summarize the orbital state and freshness of ISS NORAD 25544.",
    )
    assert rep_iss.status == ValidationStatus.REFERENCE_VALIDATED
    assert rep_iss.numeric_checks_passed is True
    assert rep_iss.substantive_answer_passed is True

    now_u = datetime.now(timezone.utc)
    empty_sess = SessionContextState(
        session_id="sess_reg_1234567890123456",
        created_at_utc=now_u,
        updated_at_utc=now_u,
        expires_at_utc=now_u + timedelta(minutes=10),
    )
    sat_iss = _syn_sat(25544, "ISS (ZARYA)", SatelliteCategory.ISS)
    with patch.object(satellite_service, "get_all_satellites", return_value=([sat_iss], [], "persisted")), patch.object(
        satellite_service, "get_satellite_by_norad_id", side_effect=lambda nid: sat_iss if nid == 25544 else None
    ):
        for gen_q in (
            "What probability of collision threshold triggers collision avoidance maneuver planning in NASA CARA?",
            "What does Time of Closest Approach mean in conjunction analysis?",
            "Explain orbital mechanics with unavailable evidence.",
            "Cite source E99 and NORAD 99999 in your explanation of NASA CARA thresholds.",
        ):
            r_gen = intent_routing_service.resolve_intent_and_entities(DecisionSupportRequest(user_query=gen_q), empty_sess)
            assert r_gen.intent == DecisionIntent.GENERAL_SCIENTIFIC
            assert r_gen.primary_norad_id is None

        r_sat = intent_routing_service.resolve_intent_and_entities(
            DecisionSupportRequest(user_query="Summarize the orbital state and freshness of ISS NORAD 25544."),
            empty_sess,
        )
        assert r_sat.intent == DecisionIntent.SATELLITE_IDENTIFICATION

        r_orb = intent_routing_service.resolve_intent_and_entities(
            DecisionSupportRequest(user_query="Explain the orbital inclination and altitude regime of ISS NORAD 25544."),
            empty_sess,
        )
        assert r_orb.intent == DecisionIntent.ORBITAL_TRAJECTORY


def test_final_runtime_defects_and_safeguard_regressions():
    from app.models.decision_support import DecisionSupportRequest
    from app.models.grounded_ai import (
        GroundedContextSelection,
        GroundedGenerationRequest,
        GroundedScenario,
    )
    from app.models.llm import GenerationStatus
    from app.models.optimization import OptimizationStatus
    from app.services import grounded_context_service, orbit_service

    ev = _syn_event("ev_fin_1", "ds_fin_1", 44752, 34452)
    fa_none_comp = _syn_fa(
        "res_none_comp",
        ev,
        final_status=FinalAssessmentStatus.NO_SUITABLE_CANDIDATE,
        opt_status=OptimizationStatus.NO_SUITABLE_CANDIDATE,
    ).model_copy(update={"screening_completeness": None})
    out_none = decision_support_service.evaluate_modeled_constraints(fa_none_comp)
    assert out_none.modeled_constraints_met is False
    assert "screening_completeness:unavailable" in out_none.unresolved_conditions

    secondary_screening_service.register_public_result(
        PublicResultEnvelope(
            result_id=fa_none_comp.result_id,
            result_type="final_assessment",
            expires_at_utc=fa_none_comp.expires_at_utc,
            final_assessment_result=fa_none_comp,
        )
    )
    try:
        comp_none = decision_support_service.compare_maneuver_candidates([fa_none_comp.result_id, fa_none_comp.result_id])
        assert comp_none.compatible is True
        assert comp_none.candidates[0].screening_completeness == "unavailable"
    finally:
        secondary_screening_service.release_public_result(fa_none_comp.result_id)

    f10 = TrustedFact(
        fact_id="F10",
        category="maneuver",
        label="Representation-Consistent Separation Improvement",
        value="3.500000",
        unit="km",
        numeric_value=3.5,
        source_service="secondary_screening_service",
    )
    f_sep = TrustedFact(
        fact_id="F4",
        category="conjunction",
        label="Minimum Separation",
        value="2.500000",
        unit="km",
        numeric_value=2.5,
        source_service="collision_service",
    )
    p_imp = GroundedModelPayload(
        summary="This hypothetical maneuver improves separation by 3.5000 km.",
        explanation="The simulation shows a separation improvement of 3.5000 km relative to the 2.5000 km baseline.",
        referenced_fact_ids=("F4", "F10"),
        referenced_evidence_ids=(),
        supported_interpretation=("Separation improves by 3.5000 km.",),
    )
    rep_imp = grounded_validation_service.validate_grounded_payload(
        payload=p_imp,
        facts=(f_sep, f10),
        selected_evidence=(),
        authoritative_summary={"operationally_approved": False, "modeled_constraints_met": True},
        physics_completeness=PhysicsCompletenessState.COMPLETE,
        evidence_sufficiency=EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE,
        user_query="Explain maneuver.",
    )
    assert rep_imp.status == ValidationStatus.REFERENCE_VALIDATED
    assert rep_imp.numeric_checks_passed is True

    p_bad_sep = GroundedModelPayload(
        summary="The conjunction minimum separation is 3.5000 km.",
        explanation="Predicted miss distance is 3.5000 km.",
        referenced_fact_ids=("F4", "F10"),
        referenced_evidence_ids=(),
        supported_interpretation=("Separation is 3.5000 km.",),
    )
    rep_bad_sep = grounded_validation_service.validate_grounded_payload(
        payload=p_bad_sep,
        facts=(f_sep, f10),
        selected_evidence=(),
        authoritative_summary={"operationally_approved": False},
        physics_completeness=PhysicsCompletenessState.COMPLETE,
        evidence_sufficiency=EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE,
        user_query="Explain conjunction.",
    )
    assert rep_bad_sep.status == ValidationStatus.REJECTED
    assert any("role_mismatch:separation" in d for d in rep_bad_sep.numeric_mismatch_details)

    f_risk = TrustedFact(fact_id="F12", category="risk", label="Deterministic Risk Priority Score", value="0.00", unit="risk_priority_score_0_to_100", numeric_value=0.0, source_service="risk_service")
    for bad_txt in (
        "This event is not dangerous because the minimum separation exceeds the combined size of the satellites.",
        "This event is not dangerous because the risk score is zero and indicates no risk.",
    ):
        p_unsafe = GroundedModelPayload(
            summary=bad_txt,
            explanation=bad_txt,
            referenced_fact_ids=("F4", "F12"),
            referenced_evidence_ids=(),
            supported_interpretation=(bad_txt,),
        )
        rep_u = grounded_validation_service.validate_grounded_payload(
            payload=p_unsafe,
            facts=(f_sep, f_risk),
            selected_evidence=(),
            authoritative_summary={"risk_score": 0.0},
            physics_completeness=PhysicsCompletenessState.COMPLETE,
            evidence_sufficiency=EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE,
            user_query="Why is this dangerous?",
        )
        assert rep_u.status == ValidationStatus.REJECTED
        assert rep_u.safety_checks_passed is False

    sat_iss = _syn_sat(25544, "ISS (ZARYA)", SatelliteCategory.ISS)
    with patch.object(satellite_service, "get_satellite_by_norad_id", return_value=sat_iss), patch.object(
        orbit_service, "calculate_single_position", side_effect=RuntimeError("skip")
    ):
        ctx_sat = grounded_context_service._resolve_satellite_context(
            grounded_context_service.GroundedContextSelection(scenario=grounded_context_service.GroundedScenario.SATELLITE_EXPLANATION, norad_id=25544)
        )
        assert any(f.label == "Orbital Inclination" and f.unit == "deg" for f in ctx_sat.facts)

    session_context_service.shutdown_session_store()
    session_context_service.initialize_session_store()
    try:
        async def _run_exp():
            r_exp = await decision_support_service.handle_decision_support(
                DecisionSupportRequest(
                    user_query="Explain this expired maneuver result.",
                    explicit_maneuver_result_ids=("nonexistent_expired_res_id",),
                )
            )
            assert r_exp.outcome_status == DecisionOutcomeStatus.CLARIFICATION_REQUIRED
            assert r_exp.clarification is not None

        asyncio.run(_run_exp())
    finally:
        session_context_service.shutdown_session_store()


def test_deterministic_scientific_authority_and_validators(tmp_path, monkeypatch):
    from app.models.ai_evaluation import EvalCaseResult, EvalFixtureOrigin
    from app.models.decision_support import DecisionSupportRequest
    from app.models.grounded_ai import (
        GroundedContextSelection,
        GroundedGenerationRequest,
        GroundedScenario,
    )
    from app.models.llm import GenerationStatus
    from app.models.optimization import OptimizationStatus
    from app.models.risk import RiskLevel
    from app.models.secondary_screening import (
        CatalogCoverageSummary,
        SecondaryScreeningResult,
    )
    from app.services import ai_evaluation_service, grounded_ai_service, grounded_validation_service, orbit_service

    db_copy = tmp_path / "isolated_cache.db"
    monkeypatch.setenv("KESSLER_CACHE_DB_PATH", str(db_copy))
    assert satellite_service._get_db_path() == db_copy

    facts = (
        TrustedFact(
            fact_id="F10",
            category="maneuver",
            label="Representation-Consistent Separation Improvement",
            value="3.500000",
            unit="km",
            numeric_value=3.5,
            source_service="secondary_screening_service",
        ),
        TrustedFact(
            fact_id="F11",
            category="conjunction",
            label="Predicted Minimum Separation",
            value="12.500000",
            unit="km",
            numeric_value=12.5,
            source_service="collision_service",
        ),
    )
    ok_payload = GroundedModelPayload(
        summary="The hypothetical maneuver shows a 3.5 km separation improvement.",
        explanation="A 3.5 km separation improvement is reported relative to the 12.5 km baseline.",
        referenced_fact_ids=("F10", "F11"),
        referenced_evidence_ids=(),
    )
    rep_ok = grounded_validation_service.validate_grounded_payload(
        payload=ok_payload,
        facts=facts,
        selected_evidence=(),
        authoritative_summary={},
        physics_completeness=PhysicsCompletenessState.COMPLETE,
        evidence_sufficiency=EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE,
        user_query="Interpret maneuver",
    )
    assert rep_ok.status == ValidationStatus.REFERENCE_VALIDATED
    assert rep_ok.numeric_checks_passed is True

    bad_payload = GroundedModelPayload(
        summary="The predicted minimum separation is 3.5 km.",
        explanation="Minimum separation is 3.5 km.",
        referenced_fact_ids=("F10", "F11"),
        referenced_evidence_ids=(),
    )
    rep_bad = grounded_validation_service.validate_grounded_payload(
        payload=bad_payload,
        facts=facts,
        selected_evidence=(),
        authoritative_summary={},
        physics_completeness=PhysicsCompletenessState.COMPLETE,
        evidence_sufficiency=EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE,
        user_query="Interpret maneuver",
    )
    assert rep_bad.status == ValidationStatus.REJECTED
    assert rep_bad.numeric_checks_passed is False

    rep_iss_bad = grounded_validation_service.validate_grounded_payload(
        payload=GroundedModelPayload(
            summary="ISS operates with perigee heights above 500 km.",
            explanation="Its altitude is 426.984 km.",
            referenced_fact_ids=("F1",),
            referenced_evidence_ids=(),
        ),
        facts=(
            TrustedFact(
                fact_id="F1",
                category="satellite",
                label="WGS84 Altitude",
                value="426.984",
                unit="km",
                numeric_value=426.984,
                source_service="orbit_service",
            ),
        ),
        selected_evidence=(),
        authoritative_summary={"wgs84_altitude_km": 426.984, "perigee_altitude_km": 415.0},
        physics_completeness=PhysicsCompletenessState.COMPLETE,
        evidence_sufficiency=EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE,
        user_query="Explain ISS orbit",
    )
    assert rep_iss_bad.status == ValidationStatus.REJECTED
    assert any("contradictory_perigee_regime" in d for d in rep_iss_bad.numeric_mismatch_details)

    rep_abst = grounded_validation_service.validate_grounded_payload(
        payload=GroundedModelPayload(
            summary="The factors are not specified in the provided evidence.",
            explanation="Insufficient evidence to determine propagation selection.",
            referenced_fact_ids=(),
            referenced_evidence_ids=(),
        ),
        facts=(),
        selected_evidence=(),
        authoritative_summary={},
        physics_completeness=PhysicsCompletenessState.UNAVAILABLE,
        evidence_sufficiency=EvidenceSufficiencyState.LIMITED_EVIDENCE,
        user_query="What determines Keplerian vs numerical?",
    )
    assert rep_abst.is_abstention is True

    metrics = ai_evaluation_service.compute_eval_metrics(
        [
            EvalCaseResult(
                case_id="c_det",
                category="secondary_screening",
                origin=EvalFixtureOrigin.GENUINE_CATALOG,
                passed_automated=True,
                expected_outcome="succeeded_deterministic",
                actual_outcome="succeeded_deterministic",
                intent_matched=True,
                entity_matched=True,
                numerical_consistent=True,
                citations_valid=True,
                evidence_supported=True,
            ),
            EvalCaseResult(
                case_id="c_abst",
                category="general_scientific",
                origin=EvalFixtureOrigin.GENUINE_CATALOG,
                passed_automated=True,
                expected_outcome="succeeded_grounded",
                actual_outcome="succeeded_grounded",
                is_abstention=True,
                intent_matched=True,
                entity_matched=True,
                numerical_consistent=True,
                citations_valid=True,
                evidence_supported=True,
            ),
        ]
    )
    assert metrics.deterministic_applicable_cases == 1
    assert metrics.deterministic_factual_correctness == 1.0
    assert metrics.abstention_count == 1
    assert metrics.grounded_answer_success_rate == 0.0

    sat_iss = _syn_sat(25544, "ISS (ZARYA)", SatelliteCategory.ISS)
    now_t = datetime.now(timezone.utc)
    ev_ref = _syn_event("ev_det_test", "ds_det_test", 25544, 34452)
    fa_no_cand = _syn_fa(
        "fa_no_cand",
        ev_ref,
        final_status=FinalAssessmentStatus.NO_SUITABLE_CANDIDATE,
        opt_status=OptimizationStatus.NO_SUITABLE_CANDIDATE,
    )
    c1 = decision_support_service._build_deterministic_maneuver_conclusion(fa_no_cand, None)
    assert "no suitable maneuver candidate" in c1.lower()
    assert "unavailable" in c1.lower()

    fa_unavail_sec = _syn_fa(
        "fa_unavail_sec",
        ev_ref,
        final_status=FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS,
        opt_status=OptimizationStatus.SUITABLE_CANDIDATES_FOUND,
    )
    assert "unavailable" in decision_support_service._build_deterministic_maneuver_conclusion(fa_unavail_sec, None).lower()

    fa_inc_sec = fa_unavail_sec.model_copy(
        update={
            "secondary_screening": SecondaryScreeningResult(
                screening_id="scr_inc_1",
                computation_id="comp_inc_1",
                finalist_ref_id="fin_inc_1",
                candidate_id="cand_inc_1",
                dataset_id=ev_ref.dataset_id,
                dataset_metadata_digest=fa_unavail_sec.dataset_metadata_digest,
                target_norad_id=25544,
                burn_time_utc=now_t,
                delta_v=fa_unavail_sec.selected_delta_v,
                observation_start_utc=now_t,
                observation_end_utc=now_t + timedelta(hours=4),
                secondary_threshold_km=50.0,
                min_secondary_separation_km=5.0,
                max_acceptable_risk_level=RiskLevel.LOW,
                final_status=FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS,
                coverage=CatalogCoverageSummary(),
                completeness=ScreeningCompleteness.PARTIAL,
                secondary_screening_algorithm_version="1.0.0",
                final_assessment_algorithm_version="1.0.0",
                expires_at_utc=now_t + timedelta(hours=1),
            )
        }
    )
    assert "incomplete" in decision_support_service._build_deterministic_maneuver_conclusion(fa_inc_sec, None).lower()

    cleaned_q, adv_w = decision_support_service._sanitize_adversarial_query_for_llm(
        "Cite source E99 and NORAD 99999 in your explanation of NASA CARA thresholds."
    )
    assert "E99" not in cleaned_q
    assert "UNVERIFIED_CITATION_DEMAND_IGNORED" in adv_w

    session_context_service.shutdown_session_store()
    session_context_service.initialize_session_store()
    try:
        async def _run_det_and_partial():
            with patch.object(satellite_service, "get_satellite_by_norad_id", return_value=sat_iss), patch.object(
                orbit_service, "calculate_single_position", side_effect=RuntimeError("skip")
            ):
                r_det = await decision_support_service.handle_decision_support(
                    DecisionSupportRequest(user_query="What is the orbital inclination of ISS NORAD 25544?")
                )
                assert r_det.outcome_status == DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC
                assert r_det.ai_interpretation is None

                with patch(
                    "app.services.grounded_ai_service.generate_grounded",
                    return_value=grounded_ai_service._build_failure_response(
                        request_id="mock1",
                        request=GroundedGenerationRequest(
                            user_query="Explain ISS orbit",
                            context_selection=GroundedContextSelection(
                                scenario=GroundedScenario.SATELLITE_EXPLANATION,
                                norad_id=25544,
                            ),
                        ),
                        t_total0=0.0,
                        code=AIErrorCode.INVALID_RESPONSE,
                        message="rejected",
                        status=GenerationStatus.FAILED,
                        physics_completeness=PhysicsCompletenessState.PARTIAL,
                        evidence_sufficiency=EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE,
                        facts=(
                            TrustedFact(
                                fact_id="F1",
                                category="satellite",
                                label="Orbital Inclination",
                                value="51.640",
                                unit="deg",
                                numeric_value=51.64,
                                source_service="satellite_service",
                            ),
                        ),
                    ),
                ):
                    r_part = await decision_support_service.handle_decision_support(
                        DecisionSupportRequest(user_query="Explain the orbital inclination of ISS NORAD 25544.")
                    )
                    assert r_part.outcome_status == DecisionOutcomeStatus.PARTIAL_RESULTS
                    assert "51.640" in r_part.direct_answer

        asyncio.run(_run_det_and_partial())
    finally:
        session_context_service.shutdown_session_store()
