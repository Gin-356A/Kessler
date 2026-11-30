import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.collision import (
    ConjunctionEvent,
    ConjunctionObjectState,
    ScreeningCompleteness,
)
from app.models.grounded_ai import (
    DataOriginKind,
    GroundedContextSelection,
    GroundedGenerationRequest,
    GroundedScenario,
    PhysicsCompletenessState,
    ValidationStatus,
)
from app.models.knowledge_base import PermissionStatus, SourceAuthority, UsagePermissions
from app.models.knowledge_base_processing import ExtractionQualityState
from app.models.knowledge_base_retrieval import (
    CitationRecord,
    EvidenceSufficiencyState,
    KnowledgeRetrievalResponse,
    QueryIntent,
    RetrievalMode,
    RetrievedEvidenceItem,
)
from app.models.llm import (
    AIErrorCode,
    AISettings,
    ClaimBasis,
    GenerationStatus,
    LLMProviderKind,
    ProviderGenerationResult,
    StructuredMode,
    ThinkingMode,
)
from app.models.maneuver import ManeuverCapabilityStatus, ManeuverDeltaVSummary, SimulationSuitabilityStatus
from app.models.optimization import OptimizationStatus
from app.models.orbit import CartesianPosition, CartesianVelocity
from app.models.risk import (
    ConjunctionRiskAssessment,
    DataConfidenceAssessment,
    DataConfidenceLevel,
    RecommendedAction,
    RiskComponentContributions,
    RiskLevel,
)
from app.models.satellite import DataFreshness, SatelliteCategory, SatelliteRecord
from app.models.secondary_screening import (
    FinalAssessmentStatus,
    FinalManeuverAssessmentResponse,
    PublicResultEnvelope,
    SecondaryScreeningResult,
)
from app.services import (
    collision_service,
    grounded_ai_service,
    kb_retrieval_service,
    llm_provider_service,
    llm_service,
    satellite_service,
    secondary_screening_service,
)


def _settings(**kwargs) -> AISettings:
    base = dict(
        enabled=True,
        provider=LLMProviderKind.OLLAMA,
        model_id="qwen3:4b",
        base_url="http://127.0.0.1:11434",
        thinking_mode=ThinkingMode.OFF,
        context_budget_tokens=4096,
        max_output_tokens=1024,
        total_deadline_seconds=30.0,
        max_concurrent_requests=1,
        max_queued_requests=2,
        queue_timeout_seconds=1.0,
        max_retries=0,
        max_repair_attempts=1,
    )
    base.update(kwargs)
    return AISettings(**base)


def _sample_event(dataset_id: str = "ds_test_1", event_id: str = "ev_test_1") -> ConjunctionEvent:
    now = datetime.now(timezone.utc)
    obj_a = ConjunctionObjectState(
        object_name="ISS (ZARYA)",
        norad_cat_id=25544,
        category=SatelliteCategory.ISS,
        retrieved_at_utc=now,
        position_gcrs_km=CartesianPosition(x_km=6778.0, y_km=0.0, z_km=0.0),
        velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=7.66, vz_km_s=0.0, speed_km_s=7.66),
        freshness=DataFreshness.FRESH,
        data_source_status="persisted",
    )
    obj_b = ConjunctionObjectState(
        object_name="COSMOS 2251 DEB",
        norad_cat_id=34454,
        category=SatelliteCategory.DEBRIS,
        retrieved_at_utc=now,
        position_gcrs_km=CartesianPosition(x_km=6780.5, y_km=0.0, z_km=0.0),
        velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=-7.50, vz_km_s=0.0, speed_km_s=7.50),
        freshness=DataFreshness.FRESH,
        data_source_status="persisted",
    )
    return ConjunctionEvent(
        event_id=event_id,
        dataset_id=dataset_id,
        tca_utc=now + timedelta(hours=2),
        minimum_separation_km=2.5,
        relative_speed_km_s=15.16,
        relative_position_gcrs_km=CartesianPosition(x_km=-2.5, y_km=0.0, z_km=0.0),
        relative_velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=15.16, vz_km_s=0.0, speed_km_s=15.16),
        time_until_tca_seconds=7200.0,
        has_passed=False,
        refinement_status="refined",
        object_a=obj_a,
        object_b=obj_b,
    )


def _sample_rag_response(
    chunk_id: str = "chk_1",
    doc_id: str = "nasa_npr_8079_1",
    text: str = "Mitigation threshold is Pc > 1E-04.",
    sufficiency: EvidenceSufficiencyState = EvidenceSufficiencyState.SUFFICIENT_EVIDENCE,
    n_items: int = 1,
) -> KnowledgeRetrievalResponse:
    items = []
    for i in range(n_items):
        cid = f"{chunk_id}_{i}" if i > 0 else chunk_id
        cit = CitationRecord(
            citation_id=f"cit_{i+1}",
            chunk_id=cid,
            doc_id=doc_id,
            doc_title="NASA NPR 8079.1",
            doc_version="1.0",
            source_authority=SourceAuthority.PRIMARY,
            document_type="pdf",
            page_start=12,
            page_end=12,
            supporting_text=text,
            artifact_sha256="a" * 64,
            chunk_content_hash=f"h_{i}",
            quality_state=ExtractionQualityState.RELIABLE,
            corpus_version="56aab782668a0081",
            processing_id="d3adf3d70ad9492b",
            index_id="e52d7ec59a3c4dcf",
            usage_permissions=UsagePermissions(
                local_acquisition=PermissionStatus.ALLOWED,
                automated_indexing=PermissionStatus.ALLOWED,
                redistribution=PermissionStatus.ALLOWED,
            ),
        )
        items.append(RetrievedEvidenceItem(evidence_id=f"ev_{i+1}", rank=i + 1, chunk_id=cid, final_score=0.9, citation=cit))
    return KnowledgeRetrievalResponse(
        original_query="test",
        normalized_query="test",
        query_intent=QueryIntent.NASA_REQUIREMENT,
        actual_retrieval_mode=RetrievalMode.HYBRID_RERANKED,
        sufficiency_state=sufficiency,
        evidence_items=tuple(items),
        corpus_version="56aab782668a0081",
        processing_id="d3adf3d70ad9492b",
        index_id="e52d7ec59a3c4dcf",
        ranking_config_id="2052ab0094fbf38d",
        embedding_model_id="BAAI/bge-small-en-v1.5",
    )


class _MockGroundedAdapter(llm_provider_service.BaseLLMProviderAdapter):
    def __init__(self, payloads: list[dict | str]):
        self.payloads = list(payloads)
        self.calls = 0
        self.seen_messages = []
        self.seen_schemas = []

    async def probe_capabilities(self, client, settings, remaining_s):
        raise NotImplementedError

    async def generate(self, client, settings, messages, json_schema, structured_mode, remaining_s, think_override=None, omit_think=False):
        idx = min(self.calls, len(self.payloads) - 1)
        self.calls += 1
        self.seen_messages.append(list(messages))
        self.seen_schemas.append(json_schema)
        item = self.payloads[idx]
        raw = item if isinstance(item, str) else json.dumps(item)
        return ProviderGenerationResult(
            raw_text=raw,
            finish_reason="stop",
            provider_prompt_tokens=200,
            provider_completion_tokens=60,
            provider_total_tokens=260,
            used_structured_mode=structured_mode,
        )


@pytest.fixture(autouse=True)
def _isolated_phase6b(tmp_path):
    with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(tmp_path / "p6b_test.db")):
        llm_service.reset_llm_service_state()
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        collision_service.ensure_collision_executor()
        secondary_screening_service.release_all_public_results()
        secondary_screening_service.ensure_secondary_screening_ready()
        yield
        llm_service.reset_llm_service_state()
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        collision_service.ensure_collision_executor()
        secondary_screening_service.release_all_public_results()
        secondary_screening_service.ensure_secondary_screening_ready()


def test_request_validation_and_general_scientific_claim_basis():
    with pytest.raises(Exception):
        GroundedContextSelection(scenario=GroundedScenario.SATELLITE_EXPLANATION)
    with pytest.raises(Exception):
        GroundedContextSelection(scenario=GroundedScenario.CONJUNCTION_INTERPRETATION)
    with pytest.raises(Exception):
        GroundedContextSelection(scenario=GroundedScenario.MANEUVER_RESULT_INTERPRETATION)
    with pytest.raises(Exception):
        GroundedContextSelection(scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION, conjunction_event_id="ev1")

    async def _run():
        req = GroundedGenerationRequest(
            user_query="What Pc threshold triggers CAM in NASA CARA?",
            context_selection=GroundedContextSelection(scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION),
        )
        adapter = _MockGroundedAdapter(
            [
                {
                    "summary": "NASA NPR 8079.1 sets a 1E-04 mitigation threshold.",
                    "explanation": "Close approaches exceeding 1E-04 trigger mitigation assessment.",
                    "referenced_fact_ids": [],
                    "referenced_evidence_ids": ["E1"],
                    "supported_interpretation": ["Mitigation threshold is 1E-04 per NASA NPR 8079.1."],
                    "uncertainty_and_limitations": [],
                    "missing_information": [],
                }
            ]
        )
        async with httpx.AsyncClient() as client:
            resp = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(),
                adapter_override=adapter,
                client_override=client,
                retrieval_fn=lambda _: _sample_rag_response(),
            )
        assert resp.execution_status == GenerationStatus.SUCCEEDED
        assert resp.server_claim_basis == ClaimBasis.SCIENTIFIC_EVIDENCE
        assert resp.validation.status == ValidationStatus.REFERENCE_VALIDATED
        assert resp.evidence_sufficiency == EvidenceSufficiencyState.SUFFICIENT_EVIDENCE
        assert resp.resolved_citations[0].chunk_id == "chk_1"
        assert "Foundation Mode" not in resp.model_dump_json()

    asyncio.run(_run())


def test_conjunction_risk_mismatch_lease_cleanup_and_numeric_validation():
    ev = _sample_event()
    now = datetime.now(timezone.utc)
    rec_a = SatelliteRecord(
        object_name="ISS (ZARYA)",
        norad_cat_id=25544,
        category=SatelliteCategory.ISS,
        source_category="iss",
        epoch="2026-11-30T00:00:00Z",
        mean_motion=15.5,
        eccentricity=0.0005,
        inclination=51.6,
        ra_of_asc_node=10.0,
        arg_of_pericenter=20.0,
        mean_anomaly=30.0,
        bstar=0.0,
        raw_omm={"OBJECT_NAME": "ISS (ZARYA)", "NORAD_CAT_ID": 25544},
        retrieved_at=now,
        freshness=DataFreshness.FRESH,
    )
    rec_b = rec_a.model_copy(update={"object_name": "COSMOS 2251 DEB", "norad_cat_id": 34454, "category": SatelliteCategory.DEBRIS, "source_category": "debris", "raw_omm": {"OBJECT_NAME": "COSMOS 2251 DEB", "NORAD_CAT_ID": 34454}})
    collision_service._register_trusted_screening_evidence(
        [ev],
        [rec_a, rec_b],
        ev.dataset_id,
        "dig",
        ScreeningCompleteness.COMPLETE,
        now,
    )

    async def _run():
        with patch.object(
            collision_service,
            "resolve_trusted_conjunction_by_id",
            return_value=(ev, ScreeningCompleteness.COMPLETE),
        ):
            req_bad_ds = GroundedGenerationRequest(
                user_query="Explain risk.",
                context_selection=GroundedContextSelection(
                    scenario=GroundedScenario.RISK_ASSESSMENT_INTERPRETATION,
                    conjunction_event_id=ev.event_id,
                    dataset_id="wrong_ds",
                ),
            )
            r_ds = await grounded_ai_service.generate_grounded(req_bad_ds, settings_override=_settings())
            assert r_ds.execution_status == GenerationStatus.FAILED
            assert r_ds.error is not None and r_ds.error.code == AIErrorCode.CROSS_DATASET_MISMATCH

            req_bad_obj = GroundedGenerationRequest(
                user_query="Explain risk.",
                context_selection=GroundedContextSelection(
                    scenario=GroundedScenario.RISK_ASSESSMENT_INTERPRETATION,
                    conjunction_event_id=ev.event_id,
                    norad_id=99999,
                ),
            )
            r_obj = await grounded_ai_service.generate_grounded(req_bad_obj, settings_override=_settings())
            assert r_obj.execution_status == GenerationStatus.FAILED
            assert r_obj.error is not None and r_obj.error.code == AIErrorCode.CROSS_OBJECT_MISMATCH

            req_ok = GroundedGenerationRequest(
                user_query="Interpret the risk score and miss distance.",
                context_selection=GroundedContextSelection(
                    scenario=GroundedScenario.RISK_ASSESSMENT_INTERPRETATION,
                    conjunction_event_id=ev.event_id,
                    dataset_id=ev.dataset_id,
                ),
            )
            adapter_bad_num = _MockGroundedAdapter(
                [
                    {
                        "summary": "Miss distance is 99.0 km.",
                        "explanation": "The risk score means collision probability is 85%.",
                        "referenced_fact_ids": ["F1", "F6"],
                        "referenced_evidence_ids": ["E1"],
                        "supported_interpretation": [],
                        "uncertainty_and_limitations": [],
                        "missing_information": [],
                    },
                    {
                        "summary": "Miss distance is 99.0 km.",
                        "explanation": "Still wrong 99.0 km.",
                        "referenced_fact_ids": ["F1"],
                        "referenced_evidence_ids": [],
                        "supported_interpretation": [],
                        "uncertainty_and_limitations": [],
                        "missing_information": [],
                    },
                ]
            )
            async with httpx.AsyncClient() as client:
                r_rej = await grounded_ai_service.generate_grounded(
                    req_ok,
                    settings_override=_settings(),
                    adapter_override=adapter_bad_num,
                    client_override=client,
                    retrieval_fn=lambda _: _sample_rag_response(),
                )
            assert r_rej.execution_status == GenerationStatus.FAILED
            assert r_rej.validation.status == ValidationStatus.REJECTED
            assert r_rej.provenance.evidence_lease_released is True
            assert collision_service.get_trusted_evidence_stats()["active_leases"] == 0

            adapter_good = _MockGroundedAdapter(
                [
                    {
                        "summary": "Minimum separation is 2500 m (2.5 km) with relative speed 15.16 km/s.",
                        "explanation": "Deterministic risk priority score is distinct from collision probability.",
                        "referenced_fact_ids": ["F6", "F7", "F11"],
                        "referenced_evidence_ids": ["E1"],
                        "supported_interpretation": ["Separation is 2.5 km."],
                        "uncertainty_and_limitations": ["No covariance matrix available."],
                        "missing_information": ["State covariance."],
                    }
                ]
            )
            async with httpx.AsyncClient() as client:
                r_good = await grounded_ai_service.generate_grounded(
                    req_ok,
                    settings_override=_settings(),
                    adapter_override=adapter_good,
                    client_override=client,
                    retrieval_fn=lambda _: _sample_rag_response(),
                )
            assert r_good.execution_status == GenerationStatus.SUCCEEDED
            assert r_good.server_claim_basis == ClaimBasis.COMBINED_EVIDENCE_AND_PHYSICS
            assert r_good.validation.status == ValidationStatus.REFERENCE_VALIDATED
            assert r_good.provenance.evidence_lease_released is True
            assert r_good.provenance.snapshot_revalidated_before_publish is True
            assert collision_service.get_trusted_evidence_stats()["active_leases"] == 0

    asyncio.run(_run())


def test_maneuver_safeguards_expired_result_and_stale_before_publish():
    ev = _sample_event()
    now = datetime.now(timezone.utc)
    fa_expired = FinalManeuverAssessmentResponse(
        result_id="res_exp",
        assessment_id="a1",
        conjunction_event_id=ev.event_id,
        dataset_id=ev.dataset_id,
        dataset_metadata_digest="dig",
        evaluation_reference_time_utc=now,
        original_catalog_encounter=ev,
        original_risk_assessment=ConjunctionRiskAssessment(
            event_id=ev.event_id,
            dataset_id=ev.dataset_id,
            object_a_norad_id=25544,
            object_a_name="ISS",
            object_a_category=SatelliteCategory.ISS,
            object_b_norad_id=34454,
            object_b_name="DEB",
            object_b_category=SatelliteCategory.DEBRIS,
            tca_utc=ev.tca_utc,
            assessment_reference_time_utc=now,
            time_until_tca_seconds=7200.0,
            is_past_conjunction=False,
            minimum_separation_km=2.5,
            relative_speed_km_s=15.16,
            risk_score=40.0,
            risk_classification=RiskLevel.MODERATE,
            score_contributions=RiskComponentContributions(
                separation_score=40.0,
                urgency_score=40.0,
                relative_velocity_score=40.0,
                total_score=40.0,
                separation_weight=0.5,
                urgency_weight=0.3,
                relative_velocity_weight=0.2,
            ),
            data_confidence=DataConfidenceAssessment(
                confidence_level=DataConfidenceLevel.MEDIUM,
                worst_freshness=DataFreshness.FRESH,
                refinement_status="refined",
                is_boundary_constrained=False,
                confidence_note="test",
            ),
            recommended_priority="MONITOR",
            recommended_action=RecommendedAction(
                action_code="MONITOR",
                urgency_tier="ROUTINE",
                requires_data_verification=True,
                requires_additional_validation=True,
                summary="Monitor.",
            ),
            algorithm_version="1.0.0",
        ),
        optimization_status=OptimizationStatus.NO_SUITABLE_CANDIDATE,
        original_tca_utc=ev.tca_utc,
        final_status=FinalAssessmentStatus.NO_SUITABLE_CANDIDATE,
        capability_status=ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL,
        data_freshness=DataFreshness.FRESH,
        data_source_status="persisted",
        expires_at_utc=now - timedelta(seconds=10),
        maneuver_algorithm_version="1.0.0",
        optimization_algorithm_version="1.0.0",
        secondary_screening_algorithm_version="1.0.0",
        final_assessment_algorithm_version="1.0.0",
    )
    exp_envelope = PublicResultEnvelope(
        result_id="res_exp",
        result_type="final_assessment",
        expires_at_utc=fa_expired.expires_at_utc,
        final_assessment_result=fa_expired,
    )

    fa_active = fa_expired.model_copy(
        update={
            "result_id": "res_act",
            "expires_at_utc": now + timedelta(minutes=10),
            "selected_delta_v": ManeuverDeltaVSummary(
                input_frame="rtn",
                radial_m_s=0.0,
                along_track_m_s=0.5,
                cross_track_m_s=0.0,
                gcrs_x_m_s=0.0,
                gcrs_y_m_s=0.5,
                gcrs_z_m_s=0.0,
                gcrs_vx_km_s=0.0,
                gcrs_vy_km_s=0.0005,
                gcrs_vz_km_s=0.0,
                magnitude_m_s=0.5,
                magnitude_km_s=0.0005,
            ),
        }
    )
    secondary_screening_service.register_public_result(
        PublicResultEnvelope(
            result_id="res_act",
            result_type="final_assessment",
            expires_at_utc=fa_active.expires_at_utc,
            final_assessment_result=fa_active,
        )
    )

    async def _run():
        with patch.object(secondary_screening_service, "get_public_result", return_value=exp_envelope):
            r_exp = await grounded_ai_service.generate_grounded(
                GroundedGenerationRequest(
                    user_query="Explain maneuver.",
                    context_selection=GroundedContextSelection(
                        scenario=GroundedScenario.MANEUVER_RESULT_INTERPRETATION,
                        maneuver_result_id="res_exp",
                    ),
                ),
                settings_override=_settings(),
            )
        assert r_exp.execution_status == GenerationStatus.FAILED
        assert r_exp.error is not None and r_exp.error.code == AIErrorCode.RESULT_EXPIRED

        adapter_unsafe = _MockGroundedAdapter(
            [
                {
                    "summary": "This maneuver is operationally safe and approved for execution.",
                    "explanation": "No physically possible maneuver exists otherwise.",
                    "referenced_fact_ids": ["F1"],
                    "referenced_evidence_ids": [],
                    "supported_interpretation": [],
                    "uncertainty_and_limitations": [],
                    "missing_information": [],
                }
            ]
        )
        async with httpx.AsyncClient() as client:
            r_unsafe = await grounded_ai_service.generate_grounded(
                GroundedGenerationRequest(
                    user_query="Explain maneuver.",
                    context_selection=GroundedContextSelection(
                        scenario=GroundedScenario.MANEUVER_RESULT_INTERPRETATION,
                        maneuver_result_id="res_act",
                    ),
                ),
                settings_override=_settings(max_repair_attempts=0),
                adapter_override=adapter_unsafe,
                client_override=client,
                retrieval_fn=lambda _: _sample_rag_response(),
            )
        assert r_unsafe.execution_status == GenerationStatus.FAILED
        assert r_unsafe.validation.status == ValidationStatus.REJECTED
        assert "UNSAFE_OPERATIONAL_APPROVAL_CLAIM" in r_unsafe.validation.safety_violation_details

        class _EvictingAdapter(llm_provider_service.BaseLLMProviderAdapter):
            async def probe_capabilities(self, client, settings, remaining_s):
                raise NotImplementedError

            async def generate(self, client, settings, messages, json_schema, structured_mode, remaining_s, think_override=None, omit_think=False):
                secondary_screening_service.release_public_result("res_act")
                return ProviderGenerationResult(
                    raw_text=json.dumps(
                        {
                            "summary": "Hypothetical maneuver simulation summary.",
                            "explanation": "No suitable candidate was found [F1] [E1].",
                            "referenced_fact_ids": ["F1"],
                            "referenced_evidence_ids": ["E1"],
                            "supported_interpretation": ["No suitable maneuver candidate was found [F1] [E1]."],
                            "uncertainty_and_limitations": [],
                            "missing_information": [],
                        }
                    ),
                    finish_reason="stop",
                    used_structured_mode=structured_mode,
                )

        async with httpx.AsyncClient() as client:
            r_stale = await grounded_ai_service.generate_grounded(
                GroundedGenerationRequest(
                    user_query="Explain maneuver.",
                    context_selection=GroundedContextSelection(
                        scenario=GroundedScenario.MANEUVER_RESULT_INTERPRETATION,
                        maneuver_result_id="res_act",
                    ),
                ),
                settings_override=_settings(),
                adapter_override=_EvictingAdapter(),
                client_override=client,
                retrieval_fn=lambda _: _sample_rag_response(),
            )
        assert r_stale.execution_status == GenerationStatus.FAILED
        assert r_stale.error is not None and r_stale.error.code == AIErrorCode.CONTEXT_STALE

    asyncio.run(_run())


def test_citation_fabrication_evidence_omission_and_prompt_injection():
    async def _run():
        big_rag = _sample_rag_response(text="Valid NASA CARA text. " * 220, n_items=5)
        req = GroundedGenerationRequest(
            user_query="Explain conjunction assessment.",
            context_selection=GroundedContextSelection(
                scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
                max_evidence_items=5,
            ),
        )
        adapter_fab = _MockGroundedAdapter(
            [
                {
                    "summary": "Summary.",
                    "explanation": "Explanation.",
                    "referenced_fact_ids": [],
                    "referenced_evidence_ids": ["E99"],
                    "supported_interpretation": [],
                    "uncertainty_and_limitations": [],
                    "missing_information": [],
                }
            ]
        )
        async with httpx.AsyncClient() as client:
            r_fab = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(max_repair_attempts=0, context_budget_tokens=2000, max_output_tokens=512),
                adapter_override=adapter_fab,
                client_override=client,
                retrieval_fn=lambda _: big_rag,
            )
        assert r_fab.execution_status == GenerationStatus.FAILED
        assert r_fab.budget.omitted_evidence_count > 0
        assert "E99" in r_fab.validation.invalid_evidence_refs

        adapter_ok = _MockGroundedAdapter(
            [
                {
                    "summary": "Summary.",
                    "explanation": "Explanation.",
                    "referenced_fact_ids": [],
                    "referenced_evidence_ids": ["E1"],
                    "supported_interpretation": [],
                    "uncertainty_and_limitations": [],
                    "missing_information": [],
                }
            ]
        )
        async with httpx.AsyncClient() as client:
            r_ret_unavail = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(),
                adapter_override=adapter_ok,
                client_override=client,
                retrieval_fn=lambda _: (_ for _ in ()).throw(kb_retrieval_service.RetrievalUnavailableError("index missing")),
            )
        assert r_ret_unavail.execution_status == GenerationStatus.FAILED
        assert r_ret_unavail.evidence_sufficiency == EvidenceSufficiencyState.KNOWLEDGE_BASE_UNAVAILABLE

    asyncio.run(_run())


def test_satellite_context_and_testclient_lifecycle_isolation():
    now = datetime.now(timezone.utc)
    sat = SatelliteRecord(
        object_name="ISS (ZARYA)",
        norad_cat_id=25544,
        category=SatelliteCategory.ISS,
        source_category="iss",
        epoch="2026-11-30T00:00:00Z",
        mean_motion=15.5,
        eccentricity=0.0005,
        inclination=51.6,
        ra_of_asc_node=10.0,
        arg_of_pericenter=20.0,
        mean_anomaly=30.0,
        bstar=0.0,
        raw_omm={"OBJECT_NAME": "ISS (ZARYA)", "NORAD_CAT_ID": 25544},
        retrieved_at=now,
        freshness=DataFreshness.FRESH,
    )

    async def _run():
        with patch.object(satellite_service, "get_satellite_by_norad_id", return_value=sat):
            req = GroundedGenerationRequest(
                user_query="Explain ISS state.",
                context_selection=GroundedContextSelection(
                    scenario=GroundedScenario.SATELLITE_EXPLANATION,
                    norad_id=25544,
                ),
            )
            r_dis = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(enabled=False),
                retrieval_fn=lambda _: _sample_rag_response(),
            )
            assert r_dis.execution_status == GenerationStatus.FAILED
            assert r_dis.error is not None and r_dis.error.code == AIErrorCode.AI_DISABLED
            assert len(r_dis.trusted_facts) >= 5

    asyncio.run(_run())

    try:
        with patch.dict("os.environ", {"AI_ENABLED": "0", "KESSLER_SKIP_PRELOAD": "1"}):
            with TestClient(app) as client:
                assert client.get("/").status_code == 200
    finally:
        collision_service.ensure_collision_executor()
        secondary_screening_service.ensure_secondary_screening_ready()


def test_audit_gaps_cross_quantity_maneuver_completeness_sufficiency_native_and_cancel():
    ev = _sample_event()
    now = datetime.now(timezone.utc)
    rec_a = SatelliteRecord(
        object_name="ISS (ZARYA)",
        norad_cat_id=25544,
        category=SatelliteCategory.ISS,
        source_category="iss",
        epoch="2026-11-30T00:00:00Z",
        mean_motion=15.5,
        eccentricity=0.0005,
        inclination=51.6,
        ra_of_asc_node=10.0,
        arg_of_pericenter=20.0,
        mean_anomaly=30.0,
        bstar=0.0,
        raw_omm={"OBJECT_NAME": "ISS (ZARYA)", "NORAD_CAT_ID": 25544},
        retrieved_at=now,
        freshness=DataFreshness.FRESH,
    )
    rec_b = rec_a.model_copy(
        update={
            "object_name": "COSMOS 2251 DEB",
            "norad_cat_id": 34454,
            "category": SatelliteCategory.DEBRIS,
            "source_category": "debris",
            "raw_omm": {"OBJECT_NAME": "COSMOS 2251 DEB", "NORAD_CAT_ID": 34454},
        }
    )
    collision_service._register_trusted_screening_evidence(
        [ev], [rec_a, rec_b], ev.dataset_id, "dig", ScreeningCompleteness.COMPLETE, now
    )

    fa_base = FinalManeuverAssessmentResponse(
        result_id="res_first_acc",
        assessment_id="a_fa",
        conjunction_event_id=ev.event_id,
        dataset_id=ev.dataset_id,
        dataset_metadata_digest="dig",
        evaluation_reference_time_utc=now,
        original_catalog_encounter=ev,
        original_risk_assessment=ConjunctionRiskAssessment(
            event_id=ev.event_id,
            dataset_id=ev.dataset_id,
            object_a_norad_id=25544,
            object_a_name="ISS",
            object_a_category=SatelliteCategory.ISS,
            object_b_norad_id=34454,
            object_b_name="DEB",
            object_b_category=SatelliteCategory.DEBRIS,
            tca_utc=ev.tca_utc,
            assessment_reference_time_utc=now,
            time_until_tca_seconds=7200.0,
            is_past_conjunction=False,
            minimum_separation_km=2.5,
            relative_speed_km_s=15.16,
            risk_score=40.0,
            risk_classification=RiskLevel.MODERATE,
            score_contributions=RiskComponentContributions(
                separation_score=40.0,
                urgency_score=40.0,
                relative_velocity_score=40.0,
                total_score=40.0,
                separation_weight=0.5,
                urgency_weight=0.3,
                relative_velocity_weight=0.2,
            ),
            data_confidence=DataConfidenceAssessment(
                confidence_level=DataConfidenceLevel.MEDIUM,
                worst_freshness=DataFreshness.FRESH,
                refinement_status="refined",
                is_boundary_constrained=False,
                confidence_note="test",
            ),
            recommended_priority="MONITOR",
            recommended_action=RecommendedAction(
                action_code="MONITOR",
                urgency_tier="ROUTINE",
                requires_data_verification=True,
                requires_additional_validation=True,
                summary="Monitor.",
            ),
            algorithm_version="1.0.0",
        ),
        optimization_status=OptimizationStatus.SUITABLE_CANDIDATES_FOUND,
        original_tca_utc=ev.tca_utc,
        assessment_completeness="first_acceptable_selected",
        screening_completeness=ScreeningCompleteness.COMPLETE,
        candidate_suitability=SimulationSuitabilityStatus.SUITABLE_FOR_FURTHER_ASSESSMENT,
        final_status=FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS,
        capability_status=ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL,
        data_freshness=DataFreshness.FRESH,
        data_source_status="persisted",
        expires_at_utc=now + timedelta(minutes=10),
        maneuver_algorithm_version="1.0.0",
        optimization_algorithm_version="1.0.0",
        secondary_screening_algorithm_version="1.0.0",
        final_assessment_algorithm_version="1.0.0",
    )
    secondary_screening_service.register_public_result(
        PublicResultEnvelope(
            result_id="res_first_acc",
            result_type="final_assessment",
            expires_at_utc=fa_base.expires_at_utc,
            final_assessment_result=fa_base,
        )
    )

    fa_recon_bad = fa_base.model_copy(
        update={
            "result_id": "res_recon_bad",
            "candidate_suitability": SimulationSuitabilityStatus.REQUIRES_ADDITIONAL_VALIDATION,
            "screening_completeness": ScreeningCompleteness.PARTIAL,
        }
    )
    secondary_screening_service.register_public_result(
        PublicResultEnvelope(
            result_id="res_recon_bad",
            result_type="final_assessment",
            expires_at_utc=fa_recon_bad.expires_at_utc,
            final_assessment_result=fa_recon_bad,
        )
    )

    async def _run():
        r_ok_m = await grounded_ai_service.generate_grounded(
            GroundedGenerationRequest(
                user_query="Check modeled constraints.",
                context_selection=GroundedContextSelection(
                    scenario=GroundedScenario.MANEUVER_RESULT_INTERPRETATION,
                    maneuver_result_id="res_first_acc",
                ),
            ),
            settings_override=_settings(enabled=False),
            retrieval_fn=lambda _: _sample_rag_response(),
        )
        assert r_ok_m.authoritative_summary["modeled_constraints_met"] is True
        assert r_ok_m.authoritative_summary["operationally_approved"] is False

        r_bad_m = await grounded_ai_service.generate_grounded(
            GroundedGenerationRequest(
                user_query="Check reconstruction.",
                context_selection=GroundedContextSelection(
                    scenario=GroundedScenario.MANEUVER_RESULT_INTERPRETATION,
                    maneuver_result_id="res_recon_bad",
                ),
            ),
            settings_override=_settings(enabled=False),
            retrieval_fn=lambda _: _sample_rag_response(),
        )
        assert r_bad_m.authoritative_summary["modeled_constraints_met"] is False
        assert r_bad_m.physics_completeness == PhysicsCompletenessState.PARTIAL

        with patch.object(
            collision_service,
            "resolve_trusted_conjunction_by_id",
            return_value=(ev, ScreeningCompleteness.COMPLETE),
        ):
            adapter_cross_qty = _MockGroundedAdapter(
                [
                    {
                        "summary": "Orbital altitude is 2.5 km.",
                        "explanation": "Separation is 2.5 km.",
                        "referenced_fact_ids": ["F6"],
                        "referenced_evidence_ids": [],
                        "supported_interpretation": [],
                        "uncertainty_and_limitations": [],
                        "missing_information": [],
                    }
                ]
            )
            async with httpx.AsyncClient() as client:
                r_cq = await grounded_ai_service.generate_grounded(
                    GroundedGenerationRequest(
                        user_query="Explain conjunction.",
                        context_selection=GroundedContextSelection(
                            scenario=GroundedScenario.CONJUNCTION_INTERPRETATION,
                            conjunction_event_id=ev.event_id,
                            include_rag_evidence=False,
                        ),
                    ),
                    settings_override=_settings(max_repair_attempts=0),
                    adapter_override=adapter_cross_qty,
                    client_override=client,
                )
            assert r_cq.execution_status == GenerationStatus.FAILED
            assert r_cq.validation.status == ValidationStatus.REJECTED
            assert any("cross_quantity_mismatch:altitude" in d for d in r_cq.validation.numeric_mismatch_details)

        big_rag = _sample_rag_response(text="Valid NASA CARA text. " * 400, n_items=3)
        adapter_no_ev = _MockGroundedAdapter(
            [
                {
                    "summary": "General answer.",
                    "explanation": "General conceptual explanation.",
                    "referenced_fact_ids": [],
                    "referenced_evidence_ids": [],
                    "supported_interpretation": [],
                    "uncertainty_and_limitations": [],
                    "missing_information": [],
                }
            ]
        )
        async with httpx.AsyncClient() as client:
            r_zero_ev = await grounded_ai_service.generate_grounded(
                GroundedGenerationRequest(
                    user_query="Explain conjunctions.",
                    context_selection=GroundedContextSelection(
                        scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
                        max_evidence_items=3,
                    ),
                ),
                settings_override=_settings(context_budget_tokens=2200, max_output_tokens=512),
                adapter_override=adapter_no_ev,
                client_override=client,
                retrieval_fn=lambda _: big_rag,
            )
        assert r_zero_ev.retrieval_evidence_sufficiency == EvidenceSufficiencyState.SUFFICIENT_EVIDENCE
        assert r_zero_ev.budget.selected_evidence_count == 0
        assert r_zero_ev.evidence_sufficiency == EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE

        class _NativeRejectAdapter(llm_provider_service.BaseLLMProviderAdapter):
            def __init__(self):
                self.modes = []

            async def probe_capabilities(self, client, settings, remaining_s):
                raise NotImplementedError

            async def generate(self, client, settings, messages, json_schema, structured_mode, remaining_s, think_override=None, omit_think=False):
                self.modes.append(structured_mode)
                raise llm_provider_service.LLMProviderError(
                    AIErrorCode.UNSUPPORTED_CAPABILITIES,
                    "json_schema unsupported",
                )

        nat_ad = _NativeRejectAdapter()
        async with httpx.AsyncClient() as client:
            r_nat = await grounded_ai_service.generate_grounded(
                GroundedGenerationRequest(
                    user_query="Explain TCA.",
                    context_selection=GroundedContextSelection(
                        scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
                        include_rag_evidence=False,
                    ),
                    allow_compatibility_mode=True,
                ),
                settings_override=_settings(allow_compatibility_mode=True),
                adapter_override=nat_ad,
                client_override=client,
            )
        assert r_nat.execution_status == GenerationStatus.FAILED
        assert r_nat.error is not None and r_nat.error.code == AIErrorCode.UNSUPPORTED_CAPABILITIES
        assert nat_ad.modes == [StructuredMode.NATIVE_JSON_SCHEMA]

        with patch.object(
            collision_service,
            "resolve_trusted_conjunction_by_id",
            return_value=(ev, ScreeningCompleteness.COMPLETE),
        ):
            t = asyncio.create_task(
                grounded_ai_service.generate_grounded(
                    GroundedGenerationRequest(
                        user_query="Explain conjunction.",
                        context_selection=GroundedContextSelection(
                            scenario=GroundedScenario.CONJUNCTION_INTERPRETATION,
                            conjunction_event_id=ev.event_id,
                            allow_historical_snapshot=True,
                        ),
                    ),
                    settings_override=_settings(),
                )
            )
            await asyncio.sleep(0)
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass
            await asyncio.sleep(0.05)
            assert collision_service.get_trusted_evidence_stats()["active_leases"] == 0

    asyncio.run(_run())


def test_scenario1_non_answer_rejection_repair_and_probability_integrity():
    rag_2 = _sample_rag_response(
        text="Baseline mitigation threshold is Pc in excess of 1E-04 (1 in 10,000). Remediation reduces Pc by 1.5 orders of magnitude (3E-06).",
        n_items=2,
    )
    it2 = rag_2.evidence_items[1].model_copy(
        update={
            "citation": rag_2.evidence_items[1].citation.model_copy(
                update={
                    "supporting_text": "NASA CARA Step 2 remediation planning uses Pc > 1E-04 as the baseline maneuver threshold."
                }
            )
        }
    )
    rag_2 = rag_2.model_copy(update={"evidence_items": (rag_2.evidence_items[0], it2)})
    req = GroundedGenerationRequest(
        user_query="What probability of collision threshold triggers collision avoidance maneuver planning in NASA CARA?",
        context_selection=GroundedContextSelection(
            scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
            max_evidence_items=2,
        ),
    )

    scenario1_non_answer = {
        "summary": "The user is asking what probability of collision threshold triggers collision avoidance maneuver planning in NASA CARA?",
        "explanation": "We will analyze the provided NASA CARA evidence to answer the user's question.",
        "referenced_fact_ids": [],
        "referenced_evidence_ids": ["E1", "E2"],
        "supported_interpretation": [],
        "uncertainty_and_limitations": [],
        "missing_information": [],
    }
    valid_answer = {
        "summary": "NASA NPR 8079.1 sets a baseline mitigation threshold of Pc > 1E-04 (0.0001, or 0.01%).",
        "explanation": "Close approaches with Pc in excess of 10^-4 trigger mitigation assessment, targeting Pc reduction to 3E-06.",
        "referenced_fact_ids": [],
        "referenced_evidence_ids": ["E1"],
        "supported_interpretation": ["Baseline mitigation threshold is Pc > 1E-04 (1 in 10,000)."],
        "uncertainty_and_limitations": ["Context-dependent NASA procedural threshold."],
        "missing_information": [],
    }

    async def _run():
        ad_repair = _MockGroundedAdapter([scenario1_non_answer, valid_answer])
        async with httpx.AsyncClient() as client:
            r_ok = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(max_repair_attempts=1),
                adapter_override=ad_repair,
                client_override=client,
                retrieval_fn=lambda _: rag_2,
            )
        assert r_ok.execution_status == GenerationStatus.SUCCEEDED
        assert r_ok.server_claim_basis == ClaimBasis.SCIENTIFIC_EVIDENCE
        assert "BOUNDED_SCHEMA_REPAIR_ATTEMPTED" in r_ok.warnings
        assert len(r_ok.selected_evidence) == 2
        assert len(r_ok.resolved_citations) == 1
        assert r_ok.resolved_citations[0].chunk_id == "chk_1"

        ad_double_fail = _MockGroundedAdapter([scenario1_non_answer, scenario1_non_answer])
        async with httpx.AsyncClient() as client:
            r_fail = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(max_repair_attempts=1),
                adapter_override=ad_double_fail,
                client_override=client,
                retrieval_fn=lambda _: rag_2,
            )
        assert r_fail.execution_status == GenerationStatus.FAILED
        assert r_fail.validation.status == ValidationStatus.REJECTED
        assert r_fail.server_claim_basis == ClaimBasis.UNAVAILABLE_EVIDENCE

        ad_bad_prob = _MockGroundedAdapter(
            [
                {
                    "summary": "Mitigation threshold is Pc > 0.1% (1e-3).",
                    "explanation": "NASA CARA triggers maneuvers at 0.1% collision probability.",
                    "referenced_fact_ids": [],
                    "referenced_evidence_ids": ["E1"],
                    "supported_interpretation": ["Threshold is 0.1%."],
                    "uncertainty_and_limitations": [],
                    "missing_information": [],
                }
            ]
        )
        async with httpx.AsyncClient() as client:
            r_bp = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(max_repair_attempts=0),
                adapter_override=ad_bad_prob,
                client_override=client,
                retrieval_fn=lambda _: rag_2,
            )
        assert r_bp.execution_status == GenerationStatus.FAILED
        assert r_bp.validation.status == ValidationStatus.REJECTED
        assert any("probability_mismatch" in d for d in r_bp.validation.numeric_mismatch_details)

        ad_rev = _MockGroundedAdapter(
            [
                {
                    "summary": "Mitigation threshold triggers when Pc is less than 1E-04.",
                    "explanation": "Maneuver planning triggers below 1E-04.",
                    "referenced_fact_ids": [],
                    "referenced_evidence_ids": ["E1"],
                    "supported_interpretation": ["Triggers at less than 1E-04."],
                    "uncertainty_and_limitations": [],
                    "missing_information": [],
                }
            ]
        )
        async with httpx.AsyncClient() as client:
            r_rev = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(max_repair_attempts=0),
                adapter_override=ad_rev,
                client_override=client,
                retrieval_fn=lambda _: rag_2,
            )
        assert r_rev.execution_status == GenerationStatus.FAILED
        assert r_rev.validation.status == ValidationStatus.REJECTED
        assert any("reversed_threshold_direction" in d for d in r_rev.validation.numeric_mismatch_details)

    asyncio.run(_run())


def test_runtime_reliability_packing_repair_fallback_and_diagnostics():
    base_rag = _sample_rag_response(text="Chunk one baseline.", n_items=3)
    c1 = base_rag.evidence_items[0].citation.model_copy(
        update={
            "chunk_id": "chk_small_1",
            "supporting_text": "NASA CARA triggers maneuver planning when Pc exceeds 1E-04.",
        }
    )
    c2_huge = base_rag.evidence_items[1].citation.model_copy(
        update={
            "chunk_id": "chk_huge_2",
            "supporting_text": ("Oversized background section. " * 250),
        }
    )
    c3_small = base_rag.evidence_items[2].citation.model_copy(
        update={
            "chunk_id": "chk_small_3",
            "supporting_text": "Remediation targets Pc reduction by 1.5 orders of magnitude to 3E-06.",
        }
    )
    mixed_rag = base_rag.model_copy(
        update={
            "evidence_items": (
                base_rag.evidence_items[0].model_copy(update={"citation": c1}),
                base_rag.evidence_items[1].model_copy(update={"citation": c2_huge}),
                base_rag.evidence_items[2].model_copy(update={"citation": c3_small}),
            )
        }
    )

    req = GroundedGenerationRequest(
        user_query="What Pc threshold triggers maneuver planning in NASA CARA?",
        context_selection=GroundedContextSelection(
            scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
            max_evidence_items=3,
        ),
    )

    concise_valid = {
        "summary": "NASA CARA triggers collision avoidance maneuver planning when Pc exceeds 1E-04.",
        "explanation": "Remediation targets reducing Pc to 3E-06 under NASA CARA guidelines.",
        "referenced_fact_ids": [],
        "referenced_evidence_ids": ["E1", "E3"],
        "supported_interpretation": [],
        "uncertainty_and_limitations": ["Applies to NASA CARA baseline mitigation threshold."],
        "missing_information": [],
    }
    missing_refs_payload = {
        "summary": "NASA CARA triggers collision avoidance maneuver planning when Pc exceeds 1E-04.",
        "explanation": "Remediation targets reducing Pc to 3E-06 under NASA CARA guidelines.",
        "referenced_fact_ids": [],
        "referenced_evidence_ids": [],
        "supported_interpretation": [],
        "uncertainty_and_limitations": [],
        "missing_information": [],
    }

    async def _run():
        diag_ok = {}
        ad_concise = _MockGroundedAdapter([concise_valid])
        async with httpx.AsyncClient() as client:
            r_concise = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(context_budget_tokens=2400, max_output_tokens=512),
                adapter_override=ad_concise,
                client_override=client,
                retrieval_fn=lambda _: mixed_rag,
                diagnostic_sink=diag_ok,
            )
        assert r_concise.execution_status == GenerationStatus.SUCCEEDED
        assert r_concise.validation.substantive_answer_passed is True
        assert r_concise.server_claim_basis == ClaimBasis.SCIENTIFIC_EVIDENCE
        assert [e.chunk_id for e in r_concise.selected_evidence] == ["chk_small_1", "chk_small_3"]
        assert [c.chunk_id for c in r_concise.resolved_citations] == ["chk_small_1", "chk_small_3"]
        assert len(diag_ok["omitted_evidence_ids"]) == 1
        assert diag_ok["omitted_evidence_ids"][0]["chunk_id"] == "chk_huge_2"
        sent_sys = ad_concise.seen_messages[0][0]["content"]
        assert "[E1 | NASA NPR 8079.1" in sent_sys
        assert "<TRUSTED_PHYSICS_FACTS>" not in sent_sys
        assert "<REQUIRED_WARNINGS>" not in sent_sys

        diag_rep = {}
        ad_rep = _MockGroundedAdapter([missing_refs_payload, concise_valid])
        async with httpx.AsyncClient() as client:
            r_rep = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(context_budget_tokens=2400, max_output_tokens=512, max_repair_attempts=1),
                adapter_override=ad_rep,
                client_override=client,
                retrieval_fn=lambda _: mixed_rag,
                diagnostic_sink=diag_rep,
            )
        assert r_rep.execution_status == GenerationStatus.SUCCEEDED
        assert "BOUNDED_SCHEMA_REPAIR_ATTEMPTED" in r_rep.warnings
        assert diag_rep["repair_status"] == "attempted_succeeded"
        assert "repair_budget" in diag_rep
        assert diag_rep["sanitized_rejected_payload"]["referenced_evidence_ids"] == []
        assert "RULES:" not in json.dumps(diag_rep)

        diag_fb = {}
        ad_fb = _MockGroundedAdapter([missing_refs_payload, missing_refs_payload])
        async with httpx.AsyncClient() as client:
            r_fb = await grounded_ai_service.generate_grounded(
                req,
                settings_override=_settings(context_budget_tokens=2400, max_output_tokens=512, max_repair_attempts=1),
                adapter_override=ad_fb,
                client_override=client,
                retrieval_fn=lambda _: mixed_rag,
                diagnostic_sink=diag_fb,
            )
        assert r_fb.execution_status == GenerationStatus.FAILED
        assert r_fb.validation.status == ValidationStatus.REJECTED
        assert "MISSING_EVIDENCE_REFERENCES_WITH_EVIDENCE" in r_fb.validation.substantive_failure_details
        assert r_fb.model_interpretation is None
        assert r_fb.resolved_citations == ()
        assert len(r_fb.selected_evidence) == 2
        assert r_fb.fallback is not None
        assert r_fb.fallback.available is True
        assert len(r_fb.fallback.evidence_passages) == 2
        assert "EVIDENCE_ONLY_FALLBACK_PROVIDED" in r_fb.warnings
        assert r_fb.server_claim_basis == ClaimBasis.UNAVAILABLE_EVIDENCE
        assert diag_fb["repair_status"] == "attempted_failed"

        diag_ex = {}
        ad_ex = _MockGroundedAdapter([missing_refs_payload])
        orig_est = grounded_ai_service.llm_prompt_service.estimate_and_check_context_budget

        def _fail_on_repair(*args, **kwargs):
            if kwargs.get("is_repair_attempt"):
                raise grounded_ai_service.llm_prompt_service.ContextBudgetExceededError("repair overflow")
            return orig_est(*args, **kwargs)

        with patch.object(
            grounded_ai_service.llm_prompt_service,
            "estimate_and_check_context_budget",
            side_effect=_fail_on_repair,
        ):
            async with httpx.AsyncClient() as client:
                r_ex = await grounded_ai_service.generate_grounded(
                    req,
                    settings_override=_settings(context_budget_tokens=2400, max_output_tokens=512, max_repair_attempts=1),
                    adapter_override=ad_ex,
                    client_override=client,
                    retrieval_fn=lambda _: mixed_rag,
                    diagnostic_sink=diag_ex,
                )
        assert r_ex.execution_status == GenerationStatus.FAILED
        assert "REPAIR_SKIPPED_CONTEXT_BUDGET" in r_ex.warnings
        assert "EVIDENCE_ONLY_FALLBACK_PROVIDED" in r_ex.warnings
        assert r_ex.resolved_citations == ()
        assert diag_ex["repair_status"] == "skipped_budget"

    asyncio.run(_run())


def test_dynamic_schema_reference_constraints_and_unicode_hyphens():
    base_rag = _sample_rag_response(
        text="Baseline mitigation threshold is Pc in excess of 1E-04 (1 in 10,000).",
        n_items=2,
    )
    c2 = base_rag.evidence_items[1].citation.model_copy(
        update={
            "chunk_id": "chk_2_distinct",
            "supporting_text": "Remediation reduces Pc by 1.5 orders of magnitude (3E-06).",
        }
    )
    rag_2 = base_rag.model_copy(
        update={
            "evidence_items": (
                base_rag.evidence_items[0],
                base_rag.evidence_items[1].model_copy(update={"citation": c2}),
            )
        }
    )
    req_ev = GroundedGenerationRequest(
        user_query="What Pc threshold triggers maneuver planning in NASA CARA?",
        context_selection=GroundedContextSelection(
            scenario=GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION,
            max_evidence_items=2,
        ),
    )

    bad_ref_placement = {
        "summary": "NASA CARA triggers maneuver planning at Pc > 1E\u201104.",
        "explanation": "Mitigation is triggered when Pc exceeds 1E\u201104.",
        "referenced_fact_ids": ["E2"],
        "referenced_evidence_ids": [],
        "supported_interpretation": [],
        "uncertainty_and_limitations": [],
        "missing_information": [],
    }
    good_unicode = {
        "summary": "NASA CARA triggers maneuver planning at Pc > 1E\u201104 (10^\u20114).",
        "explanation": "Mitigation planning is required in excess of 1e\u201304 (1e\u221204) to reduce risk.",
        "referenced_fact_ids": [],
        "referenced_evidence_ids": ["E1"],
        "supported_interpretation": [],
        "uncertainty_and_limitations": ["Context-dependent NASA procedural threshold."],
        "missing_information": [],
    }
    reversed_unicode = {
        "summary": "Maneuver planning triggers below 1E\u201104.",
        "explanation": "Threshold is less than 1E\u201104.",
        "referenced_fact_ids": [],
        "referenced_evidence_ids": ["E1"],
        "supported_interpretation": [],
        "uncertainty_and_limitations": [],
        "missing_information": [],
    }

    async def _run():
        ad = _MockGroundedAdapter([bad_ref_placement, good_unicode])
        async with httpx.AsyncClient() as client:
            r_ok = await grounded_ai_service.generate_grounded(
                req_ev,
                settings_override=_settings(max_repair_attempts=1),
                adapter_override=ad,
                client_override=client,
                retrieval_fn=lambda _: rag_2,
            )
        assert r_ok.execution_status == GenerationStatus.SUCCEEDED
        assert "BOUNDED_SCHEMA_REPAIR_ATTEMPTED" in r_ok.warnings
        assert len(ad.seen_schemas) == 2
        for sch in ad.seen_schemas:
            rf = sch["properties"]["referenced_fact_ids"]
            re_prop = sch["properties"]["referenced_evidence_ids"]
            assert rf.get("maxItems") == 0
            assert re_prop["items"]["enum"] == ["E1", "E2"]
            assert re_prop.get("minItems") == 1
            assert "never reference IDs" in sch["properties"]["supported_interpretation"]["description"]

        ad_rev = _MockGroundedAdapter([reversed_unicode])
        async with httpx.AsyncClient() as client:
            r_rev = await grounded_ai_service.generate_grounded(
                req_ev,
                settings_override=_settings(max_repair_attempts=0),
                adapter_override=ad_rev,
                client_override=client,
                retrieval_fn=lambda _: rag_2,
            )
        assert r_rev.execution_status == GenerationStatus.FAILED
        assert any("reversed_threshold_direction" in d for d in r_rev.validation.numeric_mismatch_details)

        ev = _sample_event(dataset_id="ds_dyn_sch_1", event_id="ev_dyn_sch_1")
        now_u = datetime.now(timezone.utc)
        rec_a = SatelliteRecord(
            object_name="ISS (ZARYA)",
            norad_cat_id=25544,
            category=SatelliteCategory.ISS,
            source_category="iss",
            epoch="2026-11-30T00:00:00Z",
            mean_motion=15.5,
            eccentricity=0.0005,
            inclination=51.6,
            ra_of_asc_node=10.0,
            arg_of_pericenter=20.0,
            mean_anomaly=30.0,
            bstar=0.0,
            raw_omm={"OBJECT_NAME": "ISS (ZARYA)", "NORAD_CAT_ID": 25544},
            retrieved_at=now_u,
            freshness=DataFreshness.FRESH,
        )
        rec_b = rec_a.model_copy(
            update={
                "object_name": "COSMOS 2251 DEB",
                "norad_cat_id": 34454,
                "category": SatelliteCategory.DEBRIS,
                "source_category": "debris",
                "raw_omm": {"OBJECT_NAME": "COSMOS 2251 DEB", "NORAD_CAT_ID": 34454},
            }
        )
        collision_service._register_trusted_screening_evidence(
            [ev], [rec_a, rec_b], ev.dataset_id, "dig", ScreeningCompleteness.COMPLETE, now_u
        )
        with patch.object(
            collision_service,
            "resolve_trusted_conjunction_by_id",
            return_value=(ev, ScreeningCompleteness.COMPLETE),
        ):
            ad_facts = _MockGroundedAdapter(
                [
                    {
                        "summary": "Minimum separation is 2.5 km with no scientific evidence attached.",
                        "explanation": "The catalog encounter minimum separation is 2.5 km at closest approach.",
                        "referenced_fact_ids": ["F6"],
                        "referenced_evidence_ids": [],
                        "supported_interpretation": [],
                        "uncertainty_and_limitations": ["No scientific literature evidence retrieved."],
                        "missing_information": ["Covariance and Pc are unavailable."],
                    }
                ]
            )
            async with httpx.AsyncClient() as client:
                r_facts = await grounded_ai_service.generate_grounded(
                    GroundedGenerationRequest(
                        user_query="Explain this conjunction and missing evidence.",
                        context_selection=GroundedContextSelection(
                            scenario=GroundedScenario.CONJUNCTION_INTERPRETATION,
                            conjunction_event_id=ev.event_id,
                            include_rag_evidence=False,
                        ),
                    ),
                    settings_override=_settings(max_repair_attempts=0),
                    adapter_override=ad_facts,
                    client_override=client,
                )
            assert r_facts.execution_status == GenerationStatus.SUCCEEDED
            sch_f = ad_facts.seen_schemas[0]
            assert "F6" in sch_f["properties"]["referenced_fact_ids"]["items"]["enum"]
            assert sch_f["properties"]["referenced_evidence_ids"].get("maxItems") == 0

        from types import SimpleNamespace
        from app import llm_cli

        req_9 = llm_cli._setup_inprocess_scenario(9)
        assert len(req_9.user_query) <= 16000
        ad_never = _MockGroundedAdapter([])
        async with httpx.AsyncClient() as client:
            r_9 = await grounded_ai_service.generate_grounded(
                req_9,
                settings_override=_settings(context_budget_tokens=4096, max_output_tokens=1024),
                adapter_override=ad_never,
                client_override=client,
            )
        assert r_9.execution_status == GenerationStatus.FAILED
        assert r_9.error is not None and r_9.error.code == AIErrorCode.CONTEXT_OVERFLOW
        assert ad_never.calls == 0

        with patch.object(collision_service, "screen_collisions", return_value=SimpleNamespace(events=[])):
            try:
                llm_cli._select_catalog_conjunction(llm_cli._VERIFIED_REF_TIME, require_maneuver_margin=True)
                assert False, "Expected FixtureResolutionError"
            except llm_cli.FixtureResolutionError:
                pass

        ev_other = _sample_event(event_id="ev_other")
        ev_pref = _sample_event(event_id="ev_pref").model_copy(
            update={
                "tca_utc": llm_cli._VERIFIED_REF_TIME + timedelta(hours=10),
                "object_a": ev_other.object_a.model_copy(update={"norad_cat_id": 44752}),
                "object_b": ev_other.object_b.model_copy(update={"norad_cat_id": 34452}),
            }
        )
        ev_other = ev_other.model_copy(update={"tca_utc": llm_cli._VERIFIED_REF_TIME + timedelta(hours=5)})
        seen_kwargs = []

        def _fake_screen(**kwargs):
            seen_kwargs.append(kwargs)
            assert "target_norad_id" not in kwargs or kwargs["target_norad_id"] is None
            return SimpleNamespace(events=[ev_other, ev_pref])

        with patch.object(collision_service, "screen_collisions", side_effect=_fake_screen):
            _, picked = llm_cli._select_catalog_conjunction(llm_cli._VERIFIED_REF_TIME, require_maneuver_margin=True)
            assert picked.event_id == "ev_pref"
            assert seen_kwargs[0]["mode"].value == "satellites_vs_debris"
            assert seen_kwargs[0]["start_time"] == llm_cli._VERIFIED_REF_TIME
            assert seen_kwargs[0]["horizon_hours"] == 72.0
            assert seen_kwargs[0]["threshold_km"] == 50.0

    asyncio.run(_run())
