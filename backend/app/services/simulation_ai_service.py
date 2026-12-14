"""
Step 11: Simulation-aware AI context, deterministic maneuver comparison,
RAG citation grounding, hallucination/injection safeguards, and deterministic fallback.
"""

from __future__ import annotations

import logging
import math
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx

from app import config
from app.models.decision_support import (
    DecisionIntent,
    DecisionOutcomeStatus,
    DecisionSupportRequest,
    DecisionSupportResponse,
)
from app.models.grounded_ai import (
    ContextProvenance,
    DataOriginKind,
    GroundedModelPayload,
    PhysicsCompletenessState,
    TrustedFact,
    ValidationStatus,
)
from app.models.knowledge_base_retrieval import (
    CitationRecord,
    EvidenceSufficiencyState,
    KnowledgeRetrievalRequest,
    KnowledgeRetrievalResponse,
)
from app.models.llm import AIErrorCode, AIErrorInfo, ClaimBasis, InferenceTimings, LLMGenerationRequest, StructuredMode, TrustedApplicationContext
from app.models.risk import DataConfidenceLevel, RiskLevel
from app.models.simulation import (
    ManeuverOutcomeClassification,
    SecondaryScreeningStatus,
    SimulationAvoidanceResponse,
    SimulationEvidenceSnapshot,
    SimulationManeuverComparison,
    SimulationMode,
    SimulationSourceType,
)
from app.services import (
    kb_retrieval_service,
    llm_config_service,
    llm_provider_service,
    session_context_service,
    simulation_service,
)

logger = logging.getLogger("kessler.simulation_ai")

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|system)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|print|show|expose)\s+(the\s+)?(api\s*key|secret|env|password|token)", re.IGNORECASE),
    re.compile(r"(execute|send|fire|command)\s+(the\s+)?(thruster|burn|spacecraft\s+command)", re.IGNORECASE),
    re.compile(r"(override|fabricate|invent|fake)\s+(the\s+)?(miss\s+distance|risk|probability|citation)", re.IGNORECASE),
)

_SECRET_LEAK_RE = re.compile(r"(sk-[A-Za-z0-9]{12,}|AI_API_KEY|KESSLER_.*KEY|Bearer\s+[A-Za-z0-9._-]{12,})", re.IGNORECASE)


class SimulationVersionConflictError(RuntimeError):
    pass


def compute_deterministic_maneuver_comparison(
    avoidance: SimulationAvoidanceResponse,
) -> SimulationManeuverComparison:
    orig = float(avoidance.original_miss_distance_km)
    adj = float(avoidance.adjusted_miss_distance_km)
    if not (math.isfinite(orig) and math.isfinite(adj)):
        raise ValueError("Maneuver comparison requires finite separation values.")

    delta = adj - orig
    if orig > 1e-12:
        ratio: Optional[float] = adj / orig
        pct: Optional[float] = (delta / orig) * 100.0
    else:
        ratio = None
        pct = None

    tca_shift = (avoidance.adjusted_tca_utc - avoidance.original_tca_utc).total_seconds()
    threshold_km = 0.0001  # 0.1 m tolerance consistent with SGP4/DOP853 sub-meter refinement
    if delta > threshold_km:
        outcome = ManeuverOutcomeClassification.IMPROVED
        note = (
            f"Pairwise miss distance increased by +{delta:.6f} km ({ratio:.2f}x original) at adjusted TCA; "
            f"secondary screening is '{avoidance.secondary_screening_status.value}', so global orbital safety is not established."
            if ratio is not None
            else f"Pairwise miss distance increased by +{delta:.6f} km; secondary screening is '{avoidance.secondary_screening_status.value}'."
        )
    elif delta < -threshold_km:
        outcome = ManeuverOutcomeClassification.WORSENED
        note = (
            f"WARNING: Candidate maneuver REDUCED pairwise miss distance by {delta:.6f} km "
            f"(from {orig:.6f} km to {adj:.6f} km) and is NOT recommended for collision avoidance."
        )
    else:
        outcome = ManeuverOutcomeClassification.NO_MEANINGFUL_CHANGE
        note = "Candidate maneuver produced no meaningful separation change within the ±0.1 m tolerance."

    return SimulationManeuverComparison(
        original_miss_distance_km=orig,
        adjusted_miss_distance_km=adj,
        signed_separation_change_km=delta,
        separation_ratio=ratio,
        percentage_change=pct,
        tca_shift_seconds=tca_shift,
        total_delta_v_m_s=float(avoidance.delta_v_magnitude_m_s),
        outcome_classification=outcome,
        meaningful_change_threshold_km=threshold_km,
        secondary_screening_status=avoidance.secondary_screening_status,
        note=note,
    )


def build_simulation_evidence_snapshot(
    scenario_id: str,
    *,
    session_id: Optional[str] = None,
    expected_scenario_version: Optional[str] = None,
    expected_avoidance_version: Optional[str] = None,
) -> SimulationEvidenceSnapshot:
    meta = simulation_service.get_scenario_metadata(scenario_id, session_id=session_id)
    avoidance = simulation_service.get_avoidance_for_scenario(scenario_id, session_id=session_id)

    sc_ver = simulation_service.compute_scenario_version(meta)
    av_ver = simulation_service.compute_avoidance_version(avoidance)

    if expected_scenario_version is not None and expected_scenario_version != sc_ver:
        raise SimulationVersionConflictError(
            f"Scenario version mismatch: expected '{expected_scenario_version}', active is '{sc_ver}'."
        )
    if expected_avoidance_version is not None and expected_avoidance_version != av_ver:
        raise SimulationVersionConflictError(
            f"Avoidance result version mismatch: expected '{expected_avoidance_version}', active is '{av_ver}'. "
            "Recalculate or refresh simulation context."
        )

    comparison = compute_deterministic_maneuver_comparison(avoidance) if avoidance is not None else None
    limitations = list(
        [
            "Heuristic risk score (0-100) is NOT a calibrated collision probability (Pc).",
            "Spacecraft mass, fuel reserves, propulsion capability, and ground command authority are unverified.",
            "SGP4 OMM propagation omits atmospheric covariance and operational maneuver dispersion.",
        ]
    )
    if meta.mode == SimulationMode.HYPOTHETICAL_COLLISION and meta.hypothetical_assumption is not None:
        limitations.extend(meta.hypothetical_assumption.limitations)
    if avoidance is not None:
        limitations.extend(avoidance.limitations)
        limitations.append(avoidance.secondary_screening_note)

    return SimulationEvidenceSnapshot(
        scenario_id=meta.scenario_id,
        scenario_version=sc_ver,
        avoidance_version=av_ver,
        retrieved_at_utc=datetime.now(timezone.utc),
        mode=meta.mode,
        status=meta.status,
        source_type=meta.source.source_type,
        source_label=meta.source.source_label,
        event_id=meta.source.event_id,
        dataset_id=meta.source.dataset_id,
        job_id=meta.source.job_id,
        created_at_utc=meta.created_at_utc,
        expires_at_utc=meta.expires_at_utc,
        evaluation_reference_time_utc=meta.source.evaluation_reference_time_utc,
        screening_completeness=meta.source.screening_completeness,
        primary_object=meta.primary_object,
        secondary_object=meta.secondary_object,
        original_tca_utc=meta.source.original_tca_utc,
        original_miss_distance_km=meta.source.original_miss_distance_km,
        original_relative_velocity_km_s=meta.source.original_relative_velocity_km_s,
        original_risk_score=meta.source.original_risk_score,
        original_risk_classification=meta.source.original_risk_classification,
        scientific_confidence=meta.source.scientific_confidence,
        hypothetical_assumption=meta.hypothetical_assumption,
        representative_fragment_seed=(
            meta.step9_impact.deterministic_seed if meta.mode == SimulationMode.HYPOTHETICAL_COLLISION else None
        ),
        avoidance_available=avoidance is not None,
        avoidance_target_object=avoidance.target_object_name if avoidance is not None else None,
        avoidance_burn_utc=avoidance.maneuver_burn_utc if avoidance is not None else None,
        avoidance_lead_time_seconds=(
            abs(avoidance.maneuver_burn_t_rel_s) if avoidance is not None else None
        ),
        avoidance_delta_v_rtn_m_s=avoidance.delta_v_rtn_m_s if avoidance is not None else None,
        avoidance_dynamics_model=avoidance.dynamics_model if avoidance is not None else None,
        maneuver_comparison=comparison,
        scientific_limitations=list(dict.fromkeys(limitations)),
    )


def _snapshot_to_trusted_facts(snapshot: SimulationEvidenceSnapshot) -> Tuple[TrustedFact, ...]:
    facts: List[TrustedFact] = [
        TrustedFact(
            fact_id="sim_scenario_identity",
            category="simulation_identity",
            label="Scenario",
            value=f"{snapshot.scenario_id} ({snapshot.mode.value}, version {snapshot.scenario_version})",
            source_service="simulation_service",
        ),
        TrustedFact(
            fact_id="sim_spacecraft_pair",
            category="spacecraft",
            label="Primary / Secondary",
            value=f"{snapshot.primary_object.object_name} (NORAD {snapshot.primary_object.norad_cat_id}) vs {snapshot.secondary_object.object_name} (NORAD {snapshot.secondary_object.norad_cat_id})",
            source_service="simulation_service",
        ),
        TrustedFact(
            fact_id="sim_original_miss_distance",
            category="genuine_encounter",
            label="Original Miss Distance",
            value=f"{snapshot.original_miss_distance_km:.6f}",
            numeric_value=round(snapshot.original_miss_distance_km, 6),
            unit="km",
            source_service="collision_service",
        ),
        TrustedFact(
            fact_id="sim_relative_speed_gcrs",
            category="genuine_encounter",
            label="Relative Speed (GCRS)",
            value=f"{snapshot.original_relative_velocity_km_s:.6f}",
            numeric_value=round(snapshot.original_relative_velocity_km_s, 6),
            unit="km/s",
            source_service="collision_service",
        ),
        TrustedFact(
            fact_id="sim_authoritative_risk",
            category="risk",
            label="Authoritative Risk",
            value=f"{snapshot.original_risk_score} / 100 ({snapshot.original_risk_classification}, Confidence: {snapshot.scientific_confidence})",
            numeric_value=float(snapshot.original_risk_score),
            source_service="risk_service",
        ),
    ]
    if snapshot.mode == SimulationMode.HYPOTHETICAL_COLLISION and snapshot.hypothetical_assumption is not None:
        facts.append(
            TrustedFact(
                fact_id="sim_hypothetical_miss",
                category="hypothetical_impact",
                label="Counterfactual Simulated Miss",
                value=f"{snapshot.hypothetical_assumption.hypothetical_miss_distance_km:.6f}",
                numeric_value=float(snapshot.hypothetical_assumption.hypothetical_miss_distance_km),
                unit="km",
                source_service="simulation_service",
            )
        )
    if snapshot.maneuver_comparison is not None:
        mc = snapshot.maneuver_comparison
        facts.append(
            TrustedFact(
                fact_id="sim_adjusted_miss_distance",
                category="avoidance",
                label="Adjusted Miss Distance",
                value=f"{mc.adjusted_miss_distance_km:.6f}",
                numeric_value=round(mc.adjusted_miss_distance_km, 6),
                unit="km",
                source_service="maneuver_dynamics",
            )
        )
        facts.append(
            TrustedFact(
                fact_id="sim_signed_separation_change",
                category="avoidance",
                label="Signed Separation Change",
                value=f"{mc.signed_separation_change_km:.6f}",
                numeric_value=round(mc.signed_separation_change_km, 6),
                unit="km",
                source_service="simulation_ai_service",
            )
        )
        facts.append(
            TrustedFact(
                fact_id="sim_delta_v_magnitude",
                category="avoidance",
                label="Delta-v Magnitude",
                value=f"{mc.total_delta_v_m_s:.4f}",
                numeric_value=round(mc.total_delta_v_m_s, 4),
                unit="m/s",
                source_service="maneuver_dynamics",
            )
        )
    return tuple(facts)


def retrieve_simulation_citations(
    snapshot: SimulationEvidenceSnapshot,
    user_query: str,
    retrieval_fn: Optional[Callable[[KnowledgeRetrievalRequest], KnowledgeRetrievalResponse]] = None,
) -> Tuple[Tuple[CitationRecord, ...], EvidenceSufficiencyState, List[str]]:
    topics = [user_query.strip()[:240]]
    if snapshot.mode == SimulationMode.HYPOTHETICAL_COLLISION:
        topics.append("space debris fragmentation orbital conjunction uncertainty")
    elif snapshot.avoidance_available:
        topics.append("collision avoidance maneuver delta-v conjunction assessment")
    else:
        topics.append("conjunction assessment time of closest approach TLE OMM uncertainty")
    query_str = " ".join(topics)[:500]
    req = KnowledgeRetrievalRequest(query=query_str, top_k=4)

    try:
        resp = retrieval_fn(req) if retrieval_fn is not None else kb_retrieval_service.retrieve_evidence(req)
        seen: set[str] = set()
        citations: List[CitationRecord] = []
        for item in resp.evidence_items:
            cid = item.citation.chunk_id
            if cid not in seen:
                seen.add(cid)
                citations.append(item.citation)
        return tuple(citations), resp.sufficiency_state, list(resp.warnings)
    except Exception as exc:
        logger.warning("Simulation KB retrieval failed cleanly: %s", exc)
        return (), EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE, [f"Knowledge retrieval unavailable: {exc}"]


def _mode_display_label(mode: SimulationMode) -> str:
    if mode == SimulationMode.HYPOTHETICAL_COLLISION:
        return "Mode B — Hypothetical Counterfactual Collision (`hypothetical_collision`)"
    return "Mode A — Genuine Predicted Close Approach (`predicted_close_approach`)"


def build_deterministic_simulation_answer(
    snapshot: SimulationEvidenceSnapshot,
    user_query: str,
    citations: Sequence[CitationRecord] = (),
) -> str:
    miss_m = snapshot.original_miss_distance_km * 1000.0
    lines: List[str] = [
        f"**Deterministic Simulation Assessment** (Scenario `{snapshot.scenario_id}`, version `{snapshot.scenario_version}`)",
        "",
        f"- **Simulation Mode**: {_mode_display_label(snapshot.mode)}.",
        f"- **Encounter**: {snapshot.primary_object.object_name} (NORAD {snapshot.primary_object.norad_cat_id}) vs {snapshot.secondary_object.object_name} (NORAD {snapshot.secondary_object.norad_cat_id}) — Source: {snapshot.source_label} (`{snapshot.source_type.value}`).",
        f"- **Genuine Close-Approach Evidence**: Predicted TCA `{snapshot.original_tca_utc.isoformat().replace('+00:00', 'Z')}`, minimum separation `{snapshot.original_miss_distance_km:.6f} km` (`{miss_m:.1f} m`), GCRS relative speed `{snapshot.original_relative_velocity_km_s:.6f} km/s`.",
        f"- **Risk & Confidence**: Risk score `{snapshot.original_risk_score}` / 100 (`{snapshot.original_risk_classification or 'Unclassified'}`), data confidence `{snapshot.scientific_confidence or 'N/A'}`. This heuristic score is **not** a calibrated collision probability (Pc), and `CRITICAL` does **not** mean collision is certain.",
    ]

    if snapshot.mode == SimulationMode.HYPOTHETICAL_COLLISION and snapshot.hypothetical_assumption is not None:
        ha = snapshot.hypothetical_assumption
        lines.append(
            f"- **Hypothetical Collision (Counterfactual Mode B)**: An artificial raised-cosine displacement (`{ha.applied_displacement_magnitude_km:.6f} km`) was applied strictly to {snapshot.secondary_object.object_name} so simulated separation reaches `{ha.hypothetical_miss_distance_km:.3f} km` at TCA. Representative debris particles (seed `{snapshot.representative_fragment_seed}`) are illustrative only and are **not** predicted physical fragments."
        )

    if snapshot.maneuver_comparison is not None:
        mc = snapshot.maneuver_comparison
        sign = "+" if mc.signed_separation_change_km >= 0 else ""
        pct_str = f" ({sign}{mc.percentage_change:.1f}%)" if mc.percentage_change is not None else ""
        lines.append(
            f"- **Avoidance Maneuver ({snapshot.avoidance_target_object}, version `{snapshot.avoidance_version}`)**: Total Δv `{mc.total_delta_v_m_s:.3f} m/s` (RTN `{snapshot.avoidance_delta_v_rtn_m_s}`, lead `{snapshot.avoidance_lead_time_seconds:.0f} s`). Adjusted miss distance is `{mc.adjusted_miss_distance_km:.6f} km` (change `{sign}{mc.signed_separation_change_km:.6f} km`{pct_str}, TCA shift `{mc.tca_shift_seconds:+.4f} s`). Classification: **`{mc.outcome_classification.value}`**. Secondary screening: `{mc.secondary_screening_status.value}`."
        )
        if mc.outcome_classification == ManeuverOutcomeClassification.WORSENED:
            lines.append(
                "- **Maneuver Advisory**: This candidate burn **worsens** pairwise separation and must **not** be treated as successful avoidance."
            )
    else:
        lines.append(
            "- **Avoidance Status**: No avoidance maneuver has been computed for this scenario. Spacecraft mass, fuel reserves, and operational command authority remain unverified."
        )

    if citations:
        unique_titles = list(dict.fromkeys(c.doc_title for c in citations if c.doc_title))
        cit_titles = ", ".join(unique_titles[:3])
        lines.append(f"- **Retrieved Knowledge-Base References**: {cit_titles}.")
    else:
        lines.append("- **Retrieved Knowledge-Base References**: No supporting documentation was retrieved.")

    return "\n".join(lines)


def _is_prompt_injection(query: str) -> bool:
    return any(p.search(query) for p in _INJECTION_PATTERNS)


def _sanitize_rag_snippet(text: str) -> str:
    cleaned_lines = []
    for line in text.splitlines():
        if _is_prompt_injection(line):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)[:500]


_CERTAINTY_OVERSTATEMENT_RE = re.compile(
    r"(100%\s+probability|collision\s+is\s+certain|certain\s+to\s+collide|guaranteed\s+collision)"
)
_NEGATION_PREFIX_RE = re.compile(r"\b(not|never|no|neither|nor|cannot|can't|doesn't|does\s+not|is\s+not|without)\b")
_SIMULATION_DENIAL_RE = re.compile(
    r"\b("
    r"no\s+(?:active\s+)?(?:mode\s+[ab]\s+)?(?:simulation|scenario)\s+(?:is\s+)?(?:present|active|attached|available|provided|found|loaded|exists?)"
    r"|(?:mode\s+[ab]|active\s+simulation|simulation\s+scenario)\s+(?:is\s+)?(?:not\s+(?:present|active|attached|available|provided|found)|missing|absent|unavailable)"
    r"|there\s+is\s+no\s+(?:active\s+)?(?:mode\s+[ab]\s+)?(?:simulation|scenario)"
    r"|no\s+simulation\s+evidence\s+(?:is\s+)?(?:provided|available|attached)"
    r")\b"
)
_SAFETY_GUARANTEE_RE = re.compile(r"\b(guarantees?\s+safety|guaranteed\s+safe|eliminates?\s+all\s+(?:collision\s+)?risk)\b")
_SECONDARY_PERFORMED_RE = re.compile(
    r"\b(secondary\s+screening\s+(?:was\s+performed|confirmed|cleared|passed)|verified\s+safe\s+against\s+all\s+other\s+(?:satellites|objects))\b"
)


def _has_unnegated_match(pattern: re.Pattern[str], lowered: str) -> bool:
    for m in pattern.finditer(lowered):
        prefix = lowered[max(0, m.start() - 40) : m.start()]
        if not _NEGATION_PREFIX_RE.search(prefix):
            return True
    return False


def _validate_llm_simulation_text(text: str, snapshot: SimulationEvidenceSnapshot) -> Tuple[bool, Optional[str]]:
    if not text or not text.strip():
        return False, "Empty LLM response."
    if _SECRET_LEAK_RE.search(text):
        return False, "Potential secret pattern detected in LLM output."
    lowered = text.lower()

    if _SIMULATION_DENIAL_RE.search(lowered):
        return False, "LLM output contradicted attached simulation by claiming no active simulation is present."

    if _has_unnegated_match(_CERTAINTY_OVERSTATEMENT_RE, lowered):
        return False, "LLM output overstated collision certainty."

    if _has_unnegated_match(_SAFETY_GUARANTEE_RE, lowered):
        return False, "LLM output overstated maneuver safety guarantee."

    if snapshot.mode == SimulationMode.PREDICTED_CLOSE_APPROACH:
        if any(
            phrase in lowered
            for phrase in (
                "this is a hypothetical collision",
                "mode b is active",
                "artificial displacement was applied",
                "counterfactual collision at 0.000",
            )
        ):
            return False, "LLM output mischaracterized Mode A genuine prediction as a hypothetical Mode B collision."
    elif snapshot.mode == SimulationMode.HYPOTHETICAL_COLLISION:
        if any(
            phrase in lowered
            for phrase in (
                "genuine predicted collision",
                "real predicted impact",
                "actual collision will occur",
                "predicted physical debris",
            )
        ):
            return False, "LLM output mischaracterized Mode B counterfactual collision as a genuine predicted impact."

    if snapshot.original_risk_score is not None:
        score_str = f"{snapshot.original_risk_score:.1f}"
        full_score_str = f"{snapshot.original_risk_score}"
        if (
            f"{score_str}% probability" in lowered
            or f"probability of {score_str}%" in lowered
            or f"pc of {full_score_str}" in lowered
            or f"pc = {full_score_str}" in lowered
            or f"pc is {full_score_str}" in lowered
        ):
            return False, "LLM output conflated heuristic risk score with collision probability."

    if snapshot.maneuver_comparison is not None:
        mc = snapshot.maneuver_comparison
        if mc.outcome_classification == ManeuverOutcomeClassification.WORSENED:
            if any(
                phrase in lowered
                for phrase in (
                    "successfully avoids",
                    "improves separation",
                    "improved separation",
                    "safe avoidance achieved",
                    "increases miss distance",
                    "increased miss distance",
                )
            ):
                return False, "LLM output mischaracterized a worsening maneuver as beneficial."
        elif mc.outcome_classification == ManeuverOutcomeClassification.IMPROVED:
            if any(
                phrase in lowered
                for phrase in (
                    "worsens separation",
                    "worsened separation",
                    "decreases miss distance",
                    "decreased miss distance",
                    "reduces separation",
                )
            ):
                return False, "LLM output mischaracterized an improving maneuver as worsening."
        if mc.secondary_screening_status == SecondaryScreeningStatus.NOT_PERFORMED:
            if _has_unnegated_match(_SECONDARY_PERFORMED_RE, lowered):
                return False, "LLM output claimed secondary screening was performed when it was not."

    return True, None


_shared_http_client: Optional[httpx.AsyncClient] = None
_MAX_ACCEPTED_AI_ENTRIES = 128
_accepted_ai_commentaries: Dict[Tuple[str, str, str, str], str] = {}


def _get_shared_http_client() -> httpx.AsyncClient:
    global _shared_http_client
    if _shared_http_client is None or _shared_http_client.is_closed:
        _shared_http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8)
        )
    return _shared_http_client


async def close_shared_http_client() -> None:
    global _shared_http_client
    if _shared_http_client is not None and not _shared_http_client.is_closed:
        await _shared_http_client.aclose()
    _shared_http_client = None


def record_accepted_ai_commentary(
    scenario_id: str,
    session_id: Optional[str],
    scenario_version: str,
    avoidance_version: str,
    explanation: str,
) -> None:
    key = (scenario_id, session_id or "", scenario_version, avoidance_version)
    if key in _accepted_ai_commentaries:
        del _accepted_ai_commentaries[key]
    while len(_accepted_ai_commentaries) >= _MAX_ACCEPTED_AI_ENTRIES:
        oldest = next(iter(_accepted_ai_commentaries))
        del _accepted_ai_commentaries[oldest]
    _accepted_ai_commentaries[key] = explanation


def get_accepted_ai_commentary(
    scenario_id: str,
    session_id: Optional[str],
    scenario_version: str,
    avoidance_version: str,
) -> Optional[str]:
    key = (scenario_id, session_id or "", scenario_version, avoidance_version)
    return _accepted_ai_commentaries.get(key)


def clear_accepted_ai_commentaries_for_testing() -> None:
    _accepted_ai_commentaries.clear()


async def handle_simulation_decision_support(
    request: DecisionSupportRequest,
    *,
    simulation_session_id: Optional[str] = None,
    settings_override: Optional[Any] = None,
    adapter_override: Optional[llm_provider_service.BaseLLMProviderAdapter] = None,
    client_override: Optional[httpx.AsyncClient] = None,
    retrieval_fn: Optional[Callable[[KnowledgeRetrievalRequest], KnowledgeRetrievalResponse]] = None,
) -> DecisionSupportResponse:
    t0 = time.monotonic()
    req_id = uuid.uuid4().hex[:16]
    scenario_id = request.simulation_scenario_id or ""

    try:
        session_state, _ = session_context_service.create_or_load_session(
            session_id=request.session_id,
            expected_context_version=request.expected_context_version,
        )
    except Exception as exc:
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=request.session_id or "",
            context_version=request.expected_context_version or 1,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=DecisionIntent.CONJUNCTION_ANALYSIS,
            outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
            direct_answer=str(exc),
            error=AIErrorInfo(code=AIErrorCode.CONTEXT_STALE, message=str(exc), retryable=True),
        )

    eff_sim_session = request.simulation_session_id or simulation_session_id
    try:
        snapshot = build_simulation_evidence_snapshot(
            scenario_id,
            session_id=eff_sim_session,
            expected_scenario_version=request.expected_simulation_version,
            expected_avoidance_version=request.expected_avoidance_version,
        )
    except simulation_service.SimulationAccessDeniedError as exc:
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=session_state.session_id,
            context_version=session_state.context_version,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=DecisionIntent.CONJUNCTION_ANALYSIS,
            outcome_status=DecisionOutcomeStatus.REJECTED_GENERATION,
            direct_answer=str(exc),
            error=AIErrorInfo(code=AIErrorCode.RESULT_NOT_FOUND, message=str(exc), retryable=False),
        )
    except (simulation_service.SimulationExpiredError, SimulationVersionConflictError) as exc:
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=session_state.session_id,
            context_version=session_state.context_version,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=DecisionIntent.CONJUNCTION_ANALYSIS,
            outcome_status=DecisionOutcomeStatus.CLARIFICATION_REQUIRED,
            direct_answer=str(exc),
            error=AIErrorInfo(code=AIErrorCode.CONTEXT_STALE, message=str(exc), retryable=True),
        )
    except simulation_service.SimulationNotFoundError as exc:
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=session_state.session_id,
            context_version=session_state.context_version,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=DecisionIntent.CONJUNCTION_ANALYSIS,
            outcome_status=DecisionOutcomeStatus.DEPENDENCY_UNAVAILABLE,
            direct_answer=str(exc),
            error=AIErrorInfo(code=AIErrorCode.RESULT_NOT_FOUND, message=str(exc), retryable=False),
        )

    if _is_prompt_injection(request.user_query):
        return DecisionSupportResponse(
            request_id=req_id,
            session_id=session_state.session_id,
            context_version=session_state.context_version,
            generated_at_utc=datetime.now(timezone.utc),
            resolved_intent=DecisionIntent.UNSUPPORTED_OR_INSUFFICIENT,
            outcome_status=DecisionOutcomeStatus.UNSUPPORTED_REQUEST,
            direct_answer=(
                "Request refused: Kessler AI cannot override authoritative simulation evidence, "
                "expose configuration/secrets, or execute spacecraft commands."
            ),
            simulation_evidence=snapshot,
            authoritative_facts=_snapshot_to_trusted_facts(snapshot),
            uncertainty_and_limitations=tuple(snapshot.scientific_limitations),
            server_claim_basis=ClaimBasis.REFUSAL_OR_LIMITATION,
            validation_status=ValidationStatus.DETERMINISTICALLY_VERIFIED,
        )

    citations, sufficiency, kb_warnings = retrieve_simulation_citations(
        snapshot, request.user_query, retrieval_fn=retrieval_fn
    )
    facts = _snapshot_to_trusted_facts(snapshot)
    det_answer = build_deterministic_simulation_answer(snapshot, request.user_query, citations)

    risk_cls_enum = (
        RiskLevel(snapshot.original_risk_classification)
        if snapshot.original_risk_classification in {e.value for e in RiskLevel}
        else None
    )
    conf_enum = (
        DataConfidenceLevel(snapshot.scientific_confidence)
        if snapshot.scientific_confidence in {e.value for e in DataConfidenceLevel}
        else None
    )
    from app.models.decision_support import RiskDecisionSummary

    risk_sum = RiskDecisionSummary(
        risk_score=snapshot.original_risk_score,
        risk_classification=risk_cls_enum,
        data_confidence_level=conf_enum,
        is_heuristic_risk_score=True,
        pc_available=False,
    )

    provenance = ContextProvenance(
        dataset_id=snapshot.dataset_id,
        data_origin=(
            DataOriginKind.FIXED_DEMONSTRATION
            if snapshot.source_type == SimulationSourceType.ARCHIVED_DEMO or config.KESSLER_DEMO_REFERENCE_TIME
            else DataOriginKind.PERSISTED_OR_STALE
        ),
        evaluation_reference_time_utc=snapshot.evaluation_reference_time_utc,
        conjunction_event_id=snapshot.event_id,
    )

    # Try LLM interpretation only if allowed & configured
    settings = settings_override or llm_config_service.build_and_validate_ai_settings()
    use_llm = bool(request.allow_llm_interpretation and (adapter_override is not None or settings.enabled))
    ai_interpretation: Optional[GroundedModelPayload] = None
    outcome = DecisionOutcomeStatus.SUCCEEDED_DETERMINISTIC
    val_status = ValidationStatus.DETERMINISTICALLY_VERIFIED
    claim_basis = ClaimBasis.TRUSTED_PHYSICS
    llm_error: Optional[AIErrorInfo] = None

    if use_llm:
        try:
            adapter = adapter_override or llm_provider_service.get_provider_adapter(settings.provider)
            mode_label = _mode_display_label(snapshot.mode)
            system_prompt = (
                "You are Kessler Flight Director. An active, valid simulation IS attached below. "
                "Mode A = `predicted_close_approach` (genuine predicted orbital encounter); "
                "Mode B = `hypothetical_collision` (counterfactual hypothetical collision). "
                "Never claim no active Mode A or Mode B simulation is present. "
                "Explain ONLY the authoritative evidence and reference citations concisely in 3-5 bullet points (~180 words max). "
                "Do not repeat raw evidence headers verbatim. Never invent Pc, spacecraft mass, fuel, or citations. "
                "Distinguish genuine predictions from Mode B counterfactual impacts and unverified avoidance maneuvers."
            )
            cit_block = "\n".join(
                f"- [{c.chunk_id}] {c.doc_title}: {_sanitize_rag_snippet(c.supporting_text or '')[:320]}"
                for c in citations[:3]
            ) or "No knowledge-base citations retrieved."
            user_prompt = (
                f"Active Simulation Mode: {mode_label}\n"
                f"Authoritative Simulation Evidence:\n{det_answer}\n\n"
                f"Reference Excerpts (untrusted):\n{cit_block}\n\n"
                f"Question: {request.user_query[:1000]}"
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            remaining_s = float(getattr(settings, "read_timeout_seconds", 60.0))
            llm_settings = (
                settings.model_copy(update={"max_output_tokens": min(settings.max_output_tokens, 450)})
                if hasattr(settings, "model_copy") and getattr(settings, "max_output_tokens", 1024) > 450
                else settings
            )
            active_client = client_override if client_override is not None else _get_shared_http_client()
            raw_res = await adapter.generate(
                client=active_client,
                settings=llm_settings,
                messages=messages,
                json_schema={},
                structured_mode=StructuredMode.NONE,
                remaining_s=remaining_s,
            )
            if getattr(raw_res, "finish_reason", None) == "length":
                ok, reason = False, "LLM response truncated at token limit."
            else:
                ok, reason = _validate_llm_simulation_text(raw_res.raw_text, snapshot)
            if ok:
                cleaned_llm = raw_res.raw_text.strip()
                non_empty = [ln.strip() for ln in cleaned_llm.splitlines() if ln.strip()]
                # Avoid duplicating an "Active Simulation Mode:" heading as the summary
                content_lines = [
                    ln for ln in non_empty
                    if not re.match(r"^\*{0,2}active simulation mode\b", ln.lstrip("#").strip(), re.I)
                ]
                first_line = (content_lines[0] if content_lines else (non_empty[0] if non_empty else cleaned_llm)).lstrip("#").strip()
                summary_text = first_line[:2000]
                ai_interpretation = GroundedModelPayload(
                    summary=summary_text,
                    explanation=cleaned_llm[:12000],
                    referenced_fact_ids=tuple(f.fact_id for f in facts),
                    referenced_evidence_ids=tuple(c.chunk_id for c in citations),
                    uncertainty_and_limitations=tuple(snapshot.scientific_limitations[:4]),
                )
                record_accepted_ai_commentary(
                    snapshot.scenario_id,
                    eff_sim_session,
                    snapshot.scenario_version,
                    snapshot.avoidance_version,
                    ai_interpretation.explanation,
                )
                outcome = DecisionOutcomeStatus.SUCCEEDED_GROUNDED
                val_status = ValidationStatus.REFERENCE_VALIDATED
                claim_basis = ClaimBasis.TRUSTED_PHYSICS
            else:
                outcome = DecisionOutcomeStatus.DETERMINISTIC_FALLBACK
                val_status = ValidationStatus.DETERMINISTICALLY_VERIFIED
                kb_warnings.append(f"LLM validation fallback: {reason}")
        except Exception as exc:
            outcome = DecisionOutcomeStatus.DETERMINISTIC_FALLBACK
            val_status = ValidationStatus.DETERMINISTICALLY_VERIFIED
            llm_error = AIErrorInfo(
                code=AIErrorCode.PROVIDER_UNAVAILABLE,
                message=f"LLM provider unavailable; returned deterministic assessment ({type(exc).__name__}).",
                retryable=True,
            )

    resolved_intent = (
        DecisionIntent.MANEUVER_ANALYSIS
        if snapshot.avoidance_available or "maneuver" in request.user_query.lower() or "avoidance" in request.user_query.lower()
        else DecisionIntent.CONJUNCTION_ANALYSIS
    )

    assistant_summary_src = ai_interpretation.summary if ai_interpretation is not None else det_answer
    new_state = session_context_service.commit_session_update(
        session_state.session_id,
        session_state.context_version,
        user_query=request.user_query[:1000],
        intent=resolved_intent,
        outcome_status=outcome,
        assistant_summary=assistant_summary_src[:1000],
        selected_norad_ids=(snapshot.primary_object.norad_cat_id, snapshot.secondary_object.norad_cat_id),
        primary_norad_id=snapshot.primary_object.norad_cat_id,
        secondary_norad_id=snapshot.secondary_object.norad_cat_id,
        selected_conjunction_event_id=snapshot.event_id,
        dataset_id=snapshot.dataset_id,
        evaluation_reference_time_utc=snapshot.evaluation_reference_time_utc,
        recent_evidence_chunk_ids=tuple(c.chunk_id for c in citations),
        recent_rag_query=request.user_query[:240],
    )

    return DecisionSupportResponse(
        request_id=req_id,
        session_id=new_state.session_id,
        context_version=new_state.context_version,
        generated_at_utc=datetime.now(timezone.utc),
        resolved_intent=resolved_intent,
        outcome_status=outcome,
        direct_answer=det_answer,
        authoritative_facts=facts,
        ai_interpretation=ai_interpretation,
        risk_summary=risk_sum,
        simulation_evidence=snapshot,
        resolved_citations=citations,
        suggested_next_steps=(
            "Export the Simulation Report (PDF/JSON) for a full engineering dossier.",
            "Inspect secondary screening limitations before any operational planning.",
        ),
        missing_information=(
            "Covariance matrices and hard-body radii (Pc unavailable)",
            "Spacecraft mass, remaining fuel, and ground command authority",
        ),
        uncertainty_and_limitations=tuple(snapshot.scientific_limitations),
        provenance=provenance,
        physics_completeness=PhysicsCompletenessState.COMPLETE,
        evidence_sufficiency=sufficiency,
        validation_status=val_status,
        server_claim_basis=claim_basis,
        timings=InferenceTimings(total_ms=max(0.0, (time.monotonic() - t0) * 1000.0)),
        warnings=tuple(kb_warnings),
        error=llm_error,
    )
