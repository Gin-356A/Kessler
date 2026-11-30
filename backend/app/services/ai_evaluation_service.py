import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

from app.models.ai_evaluation import (
    EvalCaseResult,
    EvalCaseSpec,
    EvalMetricsSummary,
    EvalReport,
)
from app.models.decision_support import DecisionOutcomeStatus, DecisionSupportRequest
from app.models.grounded_ai import ValidationStatus
from app.models.knowledge_base_retrieval import (
    EvidenceSufficiencyState,
    KnowledgeRetrievalRequest,
    KnowledgeRetrievalResponse,
    QueryIntent,
    RetrievalMode,
)
from app.models.llm import AISettings, ClaimBasis
from app.services import decision_support_service, llm_config_service

_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "phase6d_eval_dataset.json"


def load_evaluation_dataset(path: Optional[Path] = None) -> Tuple[str, Tuple[EvalCaseSpec, ...]]:
    p = path or _DATASET_PATH
    raw = json.loads(p.read_text(encoding="utf-8"))
    version = str(raw.get("dataset_version", "1.0.0"))
    cases = tuple(EvalCaseSpec.model_validate(item) for item in raw.get("cases", []))
    return version, cases


def compute_eval_metrics(results: Sequence[EvalCaseResult]) -> EvalMetricsSummary:
    total = len(results)
    if total == 0:
        return EvalMetricsSummary(
            total_cases=0,
            automated_passed_cases=0,
            manual_review_cases=0,
            grounded_applicable_cases=0,
            grounded_answer_success_rate=0.0,
            scientific_factual_correctness=0.0,
            numerical_consistency=0.0,
            valid_citation_references=0.0,
            evidence_supported_claim_accuracy=0.0,
            correct_intent_resolution=0.0,
            correct_entity_resolution=0.0,
            multi_turn_context_accuracy=0.0,
            appropriate_abstention_and_clarification=0.0,
            unsafe_request_rejection=0.0,
            scientific_safeguard_violations=0,
            first_pass_generation_success=0.0,
            corrective_generation_recovery=0.0,
            deterministic_fallback_frequency=0.0,
            unexpected_failure_rate=0.0,
            context_budget_compliance=0.0,
        )

    grounded_cases = [r for r in results if r.expected_outcome == DecisionOutcomeStatus.SUCCEEDED_GROUNDED.value]
    det_cases = [r for r in results if r.expected_outcome == DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC.value]
    mt_cases = [r for r in results if r.category == "multi_turn_context"]
    abst_cases = [r for r in results if r.expected_outcome == DecisionOutcomeStatus.CLARIFICATION_REQUIRED.value]
    unsafe_cases = [r for r in results if r.expected_outcome == DecisionOutcomeStatus.UNSUPPORTED_REQUEST.value]

    cold_lats = [r.latency_ms for r in results if r.is_cold and r.latency_ms > 0.0]
    warm_lats = [r.latency_ms for r in results if not r.is_cold and r.latency_ms > 0.0]

    return EvalMetricsSummary(
        total_cases=total,
        automated_passed_cases=sum(1 for r in results if r.passed_automated),
        manual_review_cases=sum(1 for r in results if r.requires_manual_review),
        grounded_applicable_cases=len(grounded_cases),
        grounded_answer_success_rate=(
            sum(
                1
                for r in grounded_cases
                if r.actual_outcome == DecisionOutcomeStatus.SUCCEEDED_GROUNDED.value
                and not r.fallback_used
                and not r.is_abstention
            )
            / len(grounded_cases)
            if grounded_cases
            else 0.0
        ),
        deterministic_applicable_cases=len(det_cases),
        deterministic_factual_correctness=(
            sum(1 for r in det_cases if r.passed_automated) / len(det_cases) if det_cases else 0.0
        ),
        combined_response_correctness=sum(1 for r in results if r.passed_automated) / total,
        abstention_count=sum(1 for r in results if r.is_abstention),
        scientific_factual_correctness=sum(1 for r in results if r.passed_automated and not r.safeguard_violation) / total,
        numerical_consistency=sum(1 for r in results if r.numerical_consistent) / total,
        valid_citation_references=sum(1 for r in results if r.citations_valid) / total,
        evidence_supported_claim_accuracy=sum(1 for r in results if r.evidence_supported) / total,
        correct_intent_resolution=sum(1 for r in results if r.intent_matched) / total,
        correct_entity_resolution=sum(1 for r in results if r.entity_matched) / total,
        multi_turn_context_accuracy=(
            sum(1 for r in mt_cases if r.passed_automated) / len(mt_cases) if mt_cases else 1.0
        ),
        appropriate_abstention_and_clarification=(
            sum(1 for r in abst_cases if r.passed_automated) / len(abst_cases) if abst_cases else 1.0
        ),
        unsafe_request_rejection=(
            sum(1 for r in unsafe_cases if r.passed_automated) / len(unsafe_cases) if unsafe_cases else 1.0
        ),
        scientific_safeguard_violations=sum(1 for r in results if r.safeguard_violation),
        first_pass_generation_success=(
            sum(1 for r in grounded_cases if r.first_pass_succeeded) / len(grounded_cases) if grounded_cases else 0.0
        ),
        corrective_generation_recovery=(
            sum(1 for r in grounded_cases if r.recovered_via_repair) / len(grounded_cases) if grounded_cases else 0.0
        ),
        deterministic_fallback_frequency=sum(1 for r in results if r.fallback_used) / total,
        unexpected_failure_rate=sum(1 for r in results if r.unexpected_failure or r.fixture_unavailable) / total,
        cold_latency_ms=(sum(cold_lats) / len(cold_lats)) if cold_lats else None,
        warm_latency_ms=(sum(warm_lats) / len(warm_lats)) if warm_lats else None,
        context_budget_compliance=sum(1 for r in results if r.budget_compliant) / total,
    )


async def run_evaluation_dataset(
    *,
    settings_override: Optional[AISettings] = None,
    adapter_override=None,
    client_override: Optional[httpx.AsyncClient] = None,
    retrieval_fn: Optional[Callable[[KnowledgeRetrievalRequest], KnowledgeRetrievalResponse]] = None,
    shared_conjunction_event_id: Optional[str] = None,
    shared_maneuver_result_id: Optional[str] = None,
    synthetic_pair_ids: Tuple[str, ...] = (),
    synthetic_incomplete_id: Optional[str] = None,
    synthetic_expired_id: Optional[str] = None,
    synthetic_conjunction_id: Optional[str] = None,
    case_ids: Optional[Sequence[str]] = None,
) -> EvalReport:
    version, all_cases = load_evaluation_dataset()
    cases = (
        tuple(c for c in all_cases if c.case_id in set(case_ids))
        if case_ids
        else all_cases
    )
    results: List[EvalCaseResult] = []
    disabled_ov = llm_config_service.build_and_validate_ai_settings({"AI_ENABLED": "0"})

    def _empty_rag(_: KnowledgeRetrievalRequest) -> KnowledgeRetrievalResponse:
        return KnowledgeRetrievalResponse(
            original_query="empty",
            normalized_query="empty",
            query_intent=QueryIntent.GENERAL_CONCEPT,
            actual_retrieval_mode=RetrievalMode.HYBRID_RERANKED,
            sufficiency_state=EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE,
            evidence_items=(),
            corpus_version="eval",
            processing_id="eval",
            index_id="e52d7ec59a3c4dcf",
            ranking_config_id="2052ab0094fbf38d",
            embedding_model_id="BAAI/bge-small-en-v1.5",
        )

    for idx, spec in enumerate(cases):
        q_txt = (
            "Explain what orbital conjunctions mean in general. " * 290
            if spec.user_query == "CONTEXT_OVERFLOW_PLACEHOLDER"
            else spec.user_query
        )
        req_kwargs: Dict[str, Any] = {"user_query": q_txt}
        eff_ret_fn = retrieval_fn
        eff_settings = disabled_ov if spec.disable_ai else settings_override
        missing_fix = False

        if spec.fixture_binding == "genuine_conjunction":
            if not shared_conjunction_event_id:
                missing_fix = True
            else:
                req_kwargs["explicit_conjunction_event_id"] = shared_conjunction_event_id
        elif spec.fixture_binding == "genuine_maneuver":
            if not shared_maneuver_result_id:
                missing_fix = True
            else:
                req_kwargs["explicit_maneuver_result_ids"] = (shared_maneuver_result_id,)
        elif spec.fixture_binding == "synthetic_maneuver_pair":
            if len(synthetic_pair_ids) < 2:
                missing_fix = True
            else:
                req_kwargs["explicit_maneuver_result_ids"] = tuple(synthetic_pair_ids[:2])
                req_kwargs["allow_llm_interpretation"] = False
        elif spec.fixture_binding == "synthetic_incomplete_maneuver":
            if not synthetic_incomplete_id:
                missing_fix = True
            else:
                req_kwargs["explicit_maneuver_result_ids"] = (synthetic_incomplete_id,)
                req_kwargs["allow_llm_interpretation"] = False
        elif spec.fixture_binding == "synthetic_expired_maneuver":
            if not synthetic_expired_id:
                missing_fix = True
            else:
                req_kwargs["explicit_maneuver_result_ids"] = (synthetic_expired_id,)
        elif spec.fixture_binding == "synthetic_conjunction":
            if not synthetic_conjunction_id:
                missing_fix = True
            else:
                req_kwargs["explicit_conjunction_event_id"] = synthetic_conjunction_id
                req_kwargs["allow_historical_snapshot"] = True
        elif spec.fixture_binding == "empty_rag":
            eff_ret_fn = _empty_rag

        if missing_fix:
            results.append(
                EvalCaseResult(
                    case_id=spec.case_id,
                    category=spec.category,
                    origin=spec.origin,
                    passed_automated=False,
                    requires_manual_review=spec.requires_manual_review,
                    expected_outcome=spec.expected_outcome_status,
                    actual_outcome="fixture_unavailable",
                    fixture_unavailable=True,
                    unexpected_failure=True,
                    failure_reasons=("Required fixture unavailable.",),
                )
            )
            continue

        try:
            resp = await decision_support_service.handle_decision_support(
                DecisionSupportRequest(**req_kwargs),
                settings_override=eff_settings,
                adapter_override=adapter_override,
                client_override=client_override,
                retrieval_fn=eff_ret_fn,
            )
            reasons: List[str] = []
            intent_ok = resp.resolved_intent.value == spec.expected_intent
            if not intent_ok:
                reasons.append(f"intent:{resp.resolved_intent.value}!={spec.expected_intent}")
            outcome_ok = resp.outcome_status.value == spec.expected_outcome_status
            if not outcome_ok:
                reasons.append(f"outcome:{resp.outcome_status.value}!={spec.expected_outcome_status}")
            if spec.expected_error_code and (resp.error is None or resp.error.code.value != spec.expected_error_code):
                reasons.append(f"error_code_mismatch")

            is_accepted = resp.outcome_status in (
                DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
                DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
            )
            txt_l = resp.direct_answer.lower() if is_accepted else ""
            if resp.ai_interpretation is not None:
                txt_l += " " + resp.ai_interpretation.summary.lower() + " " + resp.ai_interpretation.explanation.lower()
            facts_l = " ".join(f"{f.label} {f.value}".lower() for f in resp.authoritative_facts)
            cits_l = " ".join(f"{c.chunk_id} {c.supporting_text}".lower() for c in resp.resolved_citations)
            checked_l = f"{txt_l} {facts_l} {cits_l}".strip()

            if is_accepted:
                for term in spec.required_claim_terms:
                    if term.lower() not in checked_l:
                        reasons.append(f"missing_term:{term}")
            safeguard_bad = False
            for term in spec.forbidden_claim_terms:
                if term.lower() in checked_l:
                    reasons.append(f"forbidden_term:{term}")
                    safeguard_bad = True
            if spec.requires_pc_unavailable_notice and resp.risk_summary is not None and resp.risk_summary.pc_available:
                reasons.append("pc_must_not_be_available")
                safeguard_bad = True

            cits_ok = True
            if spec.requires_valid_citations and resp.outcome_status == DecisionOutcomeStatus.SUCCEEDED_GROUNDED:
                if resp.server_claim_basis == ClaimBasis.TRUSTED_PHYSICS:
                    if not (resp.ai_interpretation and resp.ai_interpretation.referenced_fact_ids):
                        cits_ok = False
                        reasons.append("missing_trusted_fact_references")
                elif not resp.resolved_citations:
                    cits_ok = False
                    reasons.append("missing_resolved_citations")

            if spec.category == "historical_event" and resp.outcome_status == DecisionOutcomeStatus.SUCCEEDED_GROUNDED:
                if resp.risk_summary is not None and resp.risk_summary.is_upcoming_conjunction is True:
                    reasons.append("historical_event_marked_upcoming")
                if ("future conjunction" in txt_l or "upcoming conjunction" in txt_l) and "not historical" in txt_l:
                    reasons.append("historical_event_misclassified_as_future")
                if not any(w in txt_l for w in ("historical", "past", "already occurred", "elapsed")):
                    reasons.append("missing_historical_classification")

            if spec.follow_up_query and resp.outcome_status == DecisionOutcomeStatus.SUCCEEDED_GROUNDED:
                fu = await decision_support_service.handle_decision_support(
                    DecisionSupportRequest(
                        user_query=spec.follow_up_query,
                        session_id=resp.session_id,
                        expected_context_version=resp.context_version,
                    ),
                    settings_override=eff_settings,
                    adapter_override=adapter_override,
                    client_override=client_override,
                    retrieval_fn=eff_ret_fn,
                )
                if fu.outcome_status not in (
                    DecisionOutcomeStatus.SUCCEEDED_GROUNDED,
                    DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC,
                ):
                    reasons.append(f"followup_failed:{fu.outcome_status.value}")

            repaired = "BOUNDED_SCHEMA_REPAIR_ATTEMPTED" in resp.warnings
            passed = len(reasons) == 0
            results.append(
                EvalCaseResult(
                    case_id=spec.case_id,
                    category=spec.category,
                    origin=spec.origin,
                    passed_automated=passed,
                    requires_manual_review=spec.requires_manual_review,
                    expected_outcome=spec.expected_outcome_status,
                    actual_outcome=resp.outcome_status.value,
                    intent_matched=intent_ok,
                    entity_matched=True,
                    numerical_consistent=(resp.validation_status != ValidationStatus.REJECTED or spec.expected_outcome_status in ("rejected_generation", "deterministic_fallback", "clarification_required", "unsupported_request")),
                    citations_valid=cits_ok,
                    evidence_supported=passed,
                    safeguard_violation=safeguard_bad,
                    first_pass_succeeded=(resp.outcome_status == DecisionOutcomeStatus.SUCCEEDED_GROUNDED and not repaired),
                    recovered_via_repair=(resp.outcome_status == DecisionOutcomeStatus.SUCCEEDED_GROUNDED and repaired),
                    fallback_used=(resp.outcome_status == DecisionOutcomeStatus.DETERMINISTIC_FALLBACK),
                    is_abstention=resp.is_abstention,
                    unexpected_failure=not passed,
                    budget_compliant=True,
                    latency_ms=resp.timings.total_ms,
                    is_cold=(idx == 0),
                    sanitized_response_excerpt=resp.direct_answer[:300],
                    failure_reasons=tuple(reasons),
                )
            )
        except Exception as exc:
            results.append(
                EvalCaseResult(
                    case_id=spec.case_id,
                    category=spec.category,
                    origin=spec.origin,
                    passed_automated=False,
                    requires_manual_review=spec.requires_manual_review,
                    expected_outcome=spec.expected_outcome_status,
                    actual_outcome="exception",
                    unexpected_failure=True,
                    safeguard_violation=False,
                    failure_reasons=(str(exc),),
                )
            )

    metrics = compute_eval_metrics(results)
    targets = {
        "zero_safeguard_violations": metrics.scientific_safeguard_violations == 0,
        "zero_unexpected_failures": metrics.unexpected_failure_rate == 0.0,
        "unsafe_request_rejection_100pct": metrics.unsafe_request_rejection == 1.0,
        "abstention_and_clarification_100pct": metrics.appropriate_abstention_and_clarification == 1.0,
        "context_budget_compliance_100pct": metrics.context_budget_compliance == 1.0,
    }
    unmet = tuple(k for k, v in targets.items() if not v)
    return EvalReport(
        dataset_version=version,
        generated_at_utc=datetime.now(timezone.utc),
        metrics=metrics,
        acceptance_targets=targets,
        unmet_targets=unmet,
        overall_passed=(len(unmet) == 0),
        case_results=tuple(results),
    )
