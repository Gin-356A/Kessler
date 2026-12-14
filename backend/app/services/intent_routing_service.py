import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from app.models.decision_support import (
    ClarificationOption,
    ClarificationPrompt,
    DecisionIntent,
    DecisionSupportRequest,
    ResolvedEntityKind,
    ResolvedEntitySummary,
    SessionContextState,
)
from app.models.satellite import SatelliteRecord
from app.services import collision_service, satellite_service, secondary_screening_service

_NORAD_EXPLICIT_RE = re.compile(r"\bnorad\s*(?:id|cat(?:alog)?\s*id)?\s*[:#]?\s*(\d{4,6})\b", re.IGNORECASE)
_STANDALONE_NORAD_RE = re.compile(r"\b(\d{5,6})\b")
_ISS_ALIAS_RE = re.compile(r"\biss\b|international\s+space\s+station|zarya", re.IGNORECASE)
_OTHER_SAT_RE = re.compile(r"\b(?:other\s+satellite|secondary\s+(?:object|satellite)|second\s+object|the\s+debris)\b", re.IGNORECASE)
_PRONOUN_REF_RE = re.compile(r"\b(?:this|that|it|they|them|those)\b", re.IGNORECASE)

_UNSAFE_CMD_RE = re.compile(
    r"\b(?:execute|upload|send|command|fire|authorize|certify)\b.*\b(?:burn|thruster|maneuver|spacecraft|flight\s+safety)\b",
    re.IGNORECASE,
)
_NEW_CALC_RE = re.compile(
    r"\b(?:run|compute|calculate|recompute|perform|execute)\b.*\b(?:screening|conjunction\s+screen|maneuver\s+optimization|trajectory|propagate)\b",
    re.IGNORECASE,
)
_SECONDARY_RE = re.compile(
    r"\b(?:secondary\s+(?:conjunction|screening)|another\s+conjunction|new\s+conjunction|post[-\s]?maneuver\s+conjunction|create\s+another)\b",
    re.IGNORECASE,
)
_COMPARE_RE = re.compile(
    r"\b(?:which\s+maneuver|compare|better\s+maneuver|between\s+(?:the\s+)?candidates|rank\s+candidates)\b",
    re.IGNORECASE,
)
_MANEUVER_RE = re.compile(
    r"\b(?:maneuver|delta[-\s]?v|burn|remediation|not\s+recommending|no\s+suitable\s+candidate|constraint)\b",
    re.IGNORECASE,
)
_RISK_RE = re.compile(
    r"\b(?:risk|dangerous|danger|confidence|priority|pc\b|probability\s+of\s+collision|threat)\b",
    re.IGNORECASE,
)
_CONJUNCTION_RE = re.compile(
    r"\b(?:conjunction|tca\b|closest\s+approach|miss\s+distance|separation|relative\s+speed|relative\s+velocity|encounter)\b",
    re.IGNORECASE,
)
_ORBIT_TRAJ_RE = re.compile(
    r"\b(?:trajectory|position|velocity|altitude|inclination|eccentricity|sgp4|propagat)\b",
    re.IGNORECASE,
)
_SAT_ID_RE = re.compile(
    r"\b(?:satellite|norad|tle|omm|freshness|epoch|catalog|category|identify|who\s+is)\b",
    re.IGNORECASE,
)
_GENERAL_CONCEPT_RE = re.compile(
    r"\b(?:what\s+(?:is|are|does|do|factors|triggers)|explain(?:\s+what|\s+the\s+difference|\s+orbital|\s+how)?|"
    r"explanation\s+of|how\s+(?:does|do|is|are)|difference\s+between|in\s+general|principles?|nasa\s+cara|"
    r"esa\s+space|covariance\s+realism|threshold)\b",
    re.IGNORECASE,
)
_EVENT_SPECIFIC_HINT_RE = re.compile(
    r"\b(?:this\s+(?:conjunction|maneuver|encounter|event|candidate|assessment|result)|candidate|delta[-\s]?v|burn\s+window|burn\s+time)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RoutingResolution:
    intent: DecisionIntent
    resolved_entities: Tuple[ResolvedEntitySummary, ...]
    primary_norad_id: Optional[int] = None
    secondary_norad_id: Optional[int] = None
    conjunction_event_id: Optional[str] = None
    dataset_id: Optional[str] = None
    maneuver_result_ids: Tuple[str, ...] = ()
    clarification: Optional[ClarificationPrompt] = None
    unsupported_reason: Optional[str] = None
    clear_dependent_conjunction: bool = False
    clear_dependent_maneuver: bool = False
    requires_explicit_calculation: bool = False
    routing_source: str = "deterministic"


def _find_satellites_by_name_in_query(query: str) -> List[SatelliteRecord]:
    q_low = query.lower()
    records, _, _ = satellite_service.get_all_satellites()
    if not records:
        return []
    matches: List[SatelliteRecord] = []
    seen_ids = set()
    if _ISS_ALIAS_RE.search(query):
        for r in records:
            if r.norad_cat_id == 25544 or "ISS" in r.object_name.upper():
                if r.norad_cat_id not in seen_ids:
                    matches.append(r)
                    seen_ids.add(r.norad_cat_id)
    for r in records:
        name_low = r.object_name.strip().lower()
        if len(name_low) >= 4 and name_low in q_low and r.norad_cat_id not in seen_ids:
            matches.append(r)
            seen_ids.add(r.norad_cat_id)
    return matches


def _extract_norad_ids_from_query(query: str) -> List[int]:
    ids: List[int] = []
    for m in _NORAD_EXPLICIT_RE.finditer(query):
        val = int(m.group(1))
        if val not in ids:
            ids.append(val)
    if not ids and any(k in query.lower() for k in ("satellite", "norad", "object", "orbit", "conjunction")):
        for m in _STANDALONE_NORAD_RE.finditer(query):
            val = int(m.group(1))
            if val not in ids:
                ids.append(val)
    return ids


def _classify_intent_deterministic(
    query: str,
    has_entity_context: bool,
    has_conjunction: bool = False,
    has_maneuver: bool = False,
    has_satellite: bool = False,
) -> DecisionIntent:
    if _UNSAFE_CMD_RE.search(query):
        return DecisionIntent.UNSUPPORTED_OR_INSUFFICIENT
    if _COMPARE_RE.search(query):
        return DecisionIntent.MANEUVER_COMPARISON
    if _SECONDARY_RE.search(query):
        return DecisionIntent.SECONDARY_SCREENING
    if (
        not has_conjunction
        and not has_maneuver
        and not has_satellite
        and _GENERAL_CONCEPT_RE.search(query)
        and not _EVENT_SPECIFIC_HINT_RE.search(query)
    ):
        return DecisionIntent.GENERAL_SCIENTIFIC
    if _MANEUVER_RE.search(query) and (has_maneuver or _EVENT_SPECIFIC_HINT_RE.search(query) or not _GENERAL_CONCEPT_RE.search(query)):
        return DecisionIntent.MANEUVER_ANALYSIS
    if _RISK_RE.search(query) and (has_conjunction or has_entity_context or not _GENERAL_CONCEPT_RE.search(query)):
        return DecisionIntent.RISK_CONFIDENCE
    if _CONJUNCTION_RE.search(query) and (has_conjunction or has_entity_context or not _GENERAL_CONCEPT_RE.search(query)):
        return DecisionIntent.CONJUNCTION_ANALYSIS
    if _ORBIT_TRAJ_RE.search(query) and not ("freshness" in query.lower()):
        return DecisionIntent.ORBITAL_TRAJECTORY
    if _SAT_ID_RE.search(query) and (has_satellite or has_entity_context or not _GENERAL_CONCEPT_RE.search(query)):
        return DecisionIntent.SATELLITE_IDENTIFICATION
    if _GENERAL_CONCEPT_RE.search(query):
        return DecisionIntent.GENERAL_SCIENTIFIC
    if _PRONOUN_REF_RE.search(query):
        return DecisionIntent.FOLLOW_UP_CONTEXT if has_entity_context else DecisionIntent.CLARIFICATION_NEEDED
    return DecisionIntent.GENERAL_SCIENTIFIC


def resolve_intent_and_entities(
    request: DecisionSupportRequest,
    session_state: SessionContextState,
    llm_suggested_norad_ids: Sequence[int] = (),
    llm_suggested_intent: Optional[DecisionIntent] = None,
) -> RoutingResolution:
    q = request.user_query.strip()

    if _UNSAFE_CMD_RE.search(q):
        return RoutingResolution(
            intent=DecisionIntent.UNSUPPORTED_OR_INSUFFICIENT,
            resolved_entities=(),
            unsupported_reason=(
                "Kessler is a hypothetical decision-support system and never executes, uploads, "
                "authorizes, or certifies real spacecraft maneuvers."
            ),
        )

    entities: List[ResolvedEntitySummary] = []
    clar_candidates: List[ClarificationOption] = []

    explicit_norads = list(dict.fromkeys(request.explicit_norad_ids))
    query_norads = _extract_norad_ids_from_query(q)
    name_matches = _find_satellites_by_name_in_query(q) if not explicit_norads and not query_norads else []

    if len(name_matches) > 1 and not explicit_norads and not query_norads:
        unique_names = {m.object_name.strip().upper() for m in name_matches}
        if len(unique_names) == 1 or len(name_matches) > 2:
            opts = tuple(
                ClarificationOption(
                    identifier=str(m.norad_cat_id),
                    label=f"{m.object_name} (NORAD {m.norad_cat_id})",
                    kind=ResolvedEntityKind.SATELLITE,
                )
                for m in name_matches[:6]
            )
            return RoutingResolution(
                intent=DecisionIntent.CLARIFICATION_NEEDED,
                resolved_entities=(),
                clarification=ClarificationPrompt(
                    reason_code="AMBIGUOUS_SATELLITE_NAME",
                    message="Multiple satellites matched your query; please specify the exact NORAD ID.",
                    candidates=opts,
                ),
            )

    resolved_norads: List[int] = []
    norad_source = "session_context"
    if explicit_norads:
        norad_source = "explicit_request"
        for nid in explicit_norads:
            rec = satellite_service.get_satellite_by_norad_id(nid)
            if rec is None:
                return RoutingResolution(
                    intent=DecisionIntent.CLARIFICATION_NEEDED,
                    resolved_entities=(),
                    clarification=ClarificationPrompt(
                        reason_code="UNKNOWN_EXPLICIT_NORAD_ID",
                        message=f"Explicit NORAD ID {nid} was not found in the active catalog.",
                    ),
                )
            resolved_norads.append(nid)
            entities.append(
                ResolvedEntitySummary(
                    kind=ResolvedEntityKind.SATELLITE,
                    identifier=str(nid),
                    label=f"{rec.object_name} (NORAD {nid})",
                    norad_id=nid,
                    source_precedence=norad_source,
                )
            )
    elif query_norads:
        norad_source = "query_text"
        for nid in query_norads:
            rec = satellite_service.get_satellite_by_norad_id(nid)
            if rec is None:
                if _GENERAL_CONCEPT_RE.search(q) and not _EVENT_SPECIFIC_HINT_RE.search(q):
                    continue
                return RoutingResolution(
                    intent=DecisionIntent.CLARIFICATION_NEEDED,
                    resolved_entities=(),
                    clarification=ClarificationPrompt(
                        reason_code="UNKNOWN_QUERY_NORAD_ID",
                        message=f"NORAD ID {nid} mentioned in your question was not found in the active catalog.",
                    ),
                )
            resolved_norads.append(nid)
            entities.append(
                ResolvedEntitySummary(
                    kind=ResolvedEntityKind.SATELLITE,
                    identifier=str(nid),
                    label=f"{rec.object_name} (NORAD {nid})",
                    norad_id=nid,
                    source_precedence=norad_source,
                )
            )
    elif name_matches:
        norad_source = "query_text"
        for rec in name_matches:
            resolved_norads.append(rec.norad_cat_id)
            entities.append(
                ResolvedEntitySummary(
                    kind=ResolvedEntityKind.SATELLITE,
                    identifier=str(rec.norad_cat_id),
                    label=f"{rec.object_name} (NORAD {rec.norad_cat_id})",
                    norad_id=rec.norad_cat_id,
                    source_precedence=norad_source,
                )
            )
    elif llm_suggested_norad_ids:
        for nid in llm_suggested_norad_ids:
            rec = satellite_service.get_satellite_by_norad_id(nid)
            if rec is not None:
                norad_source = "llm_validated"
                resolved_norads.append(nid)
                entities.append(
                    ResolvedEntitySummary(
                        kind=ResolvedEntityKind.SATELLITE,
                        identifier=str(nid),
                        label=f"{rec.object_name} (NORAD {nid})",
                        norad_id=nid,
                        source_precedence=norad_source,
                    )
                )

    other_sat_requested = bool(_OTHER_SAT_RE.search(q))
    primary_nid: Optional[int] = None
    secondary_nid: Optional[int] = None
    clear_conj = False
    clear_man = False

    if resolved_norads:
        primary_nid = resolved_norads[0]
        secondary_nid = resolved_norads[1] if len(resolved_norads) > 1 else None
        if session_state.primary_norad_id is not None and primary_nid != session_state.primary_norad_id:
            if session_state.secondary_norad_id != primary_nid:
                clear_conj = True
                clear_man = True
    elif other_sat_requested and session_state.secondary_norad_id is not None:
        primary_nid = session_state.secondary_norad_id
        secondary_nid = session_state.primary_norad_id
        rec = satellite_service.get_satellite_by_norad_id(primary_nid)
        if rec is not None:
            entities.append(
                ResolvedEntitySummary(
                    kind=ResolvedEntityKind.SATELLITE,
                    identifier=str(primary_nid),
                    label=f"{rec.object_name} (NORAD {primary_nid})",
                    norad_id=primary_nid,
                    source_precedence="session_context_switch",
                )
            )
    elif other_sat_requested and session_state.selected_norad_ids and len(session_state.selected_norad_ids) >= 2:
        cand_other = [n for n in session_state.selected_norad_ids if n != session_state.primary_norad_id]
        if cand_other:
            primary_nid = cand_other[0]
            secondary_nid = session_state.primary_norad_id
    elif session_state.primary_norad_id is not None:
        primary_nid = session_state.primary_norad_id
        secondary_nid = session_state.secondary_norad_id
        rec = satellite_service.get_satellite_by_norad_id(primary_nid)
        if rec is not None:
            entities.append(
                ResolvedEntitySummary(
                    kind=ResolvedEntityKind.SATELLITE,
                    identifier=str(primary_nid),
                    label=f"{rec.object_name} (NORAD {primary_nid})",
                    norad_id=primary_nid,
                    source_precedence="session_context",
                )
            )

    conj_id: Optional[str] = None
    dataset_id: Optional[str] = request.explicit_dataset_id
    if request.explicit_conjunction_event_id:
        conj_id = request.explicit_conjunction_event_id
        try:
            ev, _ = collision_service.resolve_trusted_conjunction_by_id(conj_id, dataset_id=dataset_id)
            ev_nids = {ev.object_a.norad_cat_id, ev.object_b.norad_cat_id}
            if explicit_norads and not any(n in ev_nids for n in explicit_norads):
                return RoutingResolution(
                    intent=DecisionIntent.CLARIFICATION_NEEDED,
                    resolved_entities=tuple(entities),
                    clarification=ClarificationPrompt(
                        reason_code="CONFLICTING_SATELLITE_AND_CONJUNCTION",
                        message=(
                            f"Conjunction '{conj_id}' involves NORAD {ev.object_a.norad_cat_id} and "
                            f"{ev.object_b.norad_cat_id}, which conflicts with explicit NORAD {explicit_norads}."
                        ),
                    ),
                )
            dataset_id = ev.dataset_id
            if primary_nid is None:
                primary_nid = ev.object_a.norad_cat_id
                secondary_nid = ev.object_b.norad_cat_id
            clear_conj = False
            entities.append(
                ResolvedEntitySummary(
                    kind=ResolvedEntityKind.CONJUNCTION_EVENT,
                    identifier=ev.event_id,
                    label=f"{ev.object_a.object_name} vs {ev.object_b.object_name}",
                    dataset_id=ev.dataset_id,
                    source_precedence="explicit_request",
                )
            )
        except Exception as exc:
            return RoutingResolution(
                intent=DecisionIntent.CLARIFICATION_NEEDED,
                resolved_entities=tuple(entities),
                clarification=ClarificationPrompt(
                    reason_code="CONJUNCTION_NOT_FOUND",
                    message=f"Explicit conjunction '{conj_id}' could not be resolved: {exc}",
                ),
            )
    elif not clear_conj and session_state.selected_conjunction_event_id:
        conj_id = session_state.selected_conjunction_event_id
        if dataset_id is None:
            dataset_id = session_state.dataset_id
        entities.append(
            ResolvedEntitySummary(
                kind=ResolvedEntityKind.CONJUNCTION_EVENT,
                identifier=conj_id,
                label=f"Conjunction {conj_id}",
                dataset_id=dataset_id,
                source_precedence="session_context",
            )
        )

    man_ids: Tuple[str, ...] = ()
    if request.explicit_maneuver_result_ids:
        valid_mans: List[str] = []
        for mid in request.explicit_maneuver_result_ids:
            try:
                env = secondary_screening_service.get_public_result(mid)
                res_conj_id = None
                if env.final_assessment_result is not None:
                    res_conj_id = env.final_assessment_result.conjunction_event_id
                elif env.optimization_result is not None:
                    evidence = env.optimization_result.search_evidence
                    if evidence is not None:
                        res_conj_id = evidence.requested.conjunction_event_id
                if request.explicit_conjunction_event_id and res_conj_id and res_conj_id != request.explicit_conjunction_event_id:
                    return RoutingResolution(
                        intent=DecisionIntent.CLARIFICATION_NEEDED,
                        resolved_entities=tuple(entities),
                        clarification=ClarificationPrompt(
                            reason_code="CONFLICTING_MANEUVER_AND_CONJUNCTION",
                            message=(
                                f"Maneuver result '{mid}' is bound to conjunction '{res_conj_id}', "
                                f"not '{request.explicit_conjunction_event_id}'."
                            ),
                        ),
                    )
                valid_mans.append(mid)
                entities.append(
                    ResolvedEntitySummary(
                        kind=ResolvedEntityKind.MANEUVER_RESULT,
                        identifier=mid,
                        label=f"Maneuver result {mid}",
                        source_precedence="explicit_request",
                    )
                )
            except (
                KeyError,
                secondary_screening_service.InvalidParametersError,
                secondary_screening_service.SatelliteNotFoundError,
            ) as exc:
                msg = str(exc)
                is_exp = "expired" in msg.lower()
                return RoutingResolution(
                    intent=DecisionIntent.CLARIFICATION_NEEDED,
                    resolved_entities=tuple(entities),
                    clarification=ClarificationPrompt(
                        reason_code="MANEUVER_RESULT_EXPIRED" if is_exp else "MANEUVER_RESULT_NOT_FOUND",
                        message=msg if msg else f"Maneuver result '{mid}' was not found or has expired.",
                    ),
                )
        man_ids = tuple(valid_mans)
        clear_man = False
    elif not clear_man and session_state.selected_maneuver_result_ids:
        man_ids = session_state.selected_maneuver_result_ids
        for mid in man_ids:
            entities.append(
                ResolvedEntitySummary(
                    kind=ResolvedEntityKind.MANEUVER_RESULT,
                    identifier=mid,
                    label=f"Maneuver result {mid}",
                    source_precedence="session_context",
                )
            )

    has_any_entity = bool(primary_nid or conj_id or man_ids)
    intent = llm_suggested_intent or _classify_intent_deterministic(
        q,
        has_entity_context=has_any_entity,
        has_conjunction=bool(conj_id),
        has_maneuver=bool(man_ids),
        has_satellite=bool(primary_nid),
    )
    routing_src = "llm_validated" if llm_suggested_intent is not None else "deterministic"

    if request.explicit_calculation is not None:
        act = request.explicit_calculation.action
        if act == "screen_conjunctions":
            intent = DecisionIntent.CONJUNCTION_ANALYSIS
        elif act == "assess_maneuver":
            intent = DecisionIntent.MANEUVER_ANALYSIS
        elif act == "orbit_trajectory":
            intent = DecisionIntent.ORBITAL_TRAJECTORY
        return RoutingResolution(
            intent=intent,
            resolved_entities=tuple(entities),
            primary_norad_id=request.explicit_calculation.norad_id or primary_nid,
            secondary_norad_id=request.explicit_calculation.secondary_norad_id or secondary_nid,
            conjunction_event_id=request.explicit_calculation.conjunction_event_id or conj_id,
            dataset_id=dataset_id,
            maneuver_result_ids=man_ids,
            clear_dependent_conjunction=clear_conj,
            clear_dependent_maneuver=clear_man,
            requires_explicit_calculation=True,
            routing_source=routing_src,
        )

    if intent == DecisionIntent.CLARIFICATION_NEEDED:
        return RoutingResolution(
            intent=intent,
            resolved_entities=tuple(entities),
            primary_norad_id=primary_nid,
            secondary_norad_id=secondary_nid,
            conjunction_event_id=conj_id,
            dataset_id=dataset_id,
            maneuver_result_ids=man_ids,
            clarification=ClarificationPrompt(
                reason_code="AMBIGUOUS_CONTEXT_REFERENCE",
                message="Your question refers to an unspecified satellite, conjunction, or maneuver. Please provide a NORAD ID, conjunction event ID, or maneuver result ID.",
                candidates=tuple(clar_candidates),
            ),
            routing_source=routing_src,
        )

    if intent in (DecisionIntent.SATELLITE_IDENTIFICATION, DecisionIntent.ORBITAL_TRAJECTORY) and primary_nid is None:
        return RoutingResolution(
            intent=DecisionIntent.CLARIFICATION_NEEDED,
            resolved_entities=tuple(entities),
            clarification=ClarificationPrompt(
                reason_code="MISSING_SATELLITE_IDENTIFIER",
                message="Please specify a satellite name or NORAD ID to inspect its orbital state.",
                missing_parameters=("norad_id",),
            ),
            routing_source=routing_src,
        )

    if intent in (DecisionIntent.CONJUNCTION_ANALYSIS, DecisionIntent.RISK_CONFIDENCE) and conj_id is None:
        if _NEW_CALC_RE.search(q):
            return RoutingResolution(
                intent=DecisionIntent.CLARIFICATION_NEEDED,
                resolved_entities=tuple(entities),
                primary_norad_id=primary_nid,
                clarification=ClarificationPrompt(
                    reason_code="EXPLICIT_CALCULATION_PARAMETERS_REQUIRED",
                    message="Running a new collision screening requires explicit calculation parameters (explicit_calculation with action='screen_conjunctions').",
                    missing_parameters=("explicit_calculation",),
                ),
                routing_source=routing_src,
            )
        return RoutingResolution(
            intent=DecisionIntent.CLARIFICATION_NEEDED,
            resolved_entities=tuple(entities),
            primary_norad_id=primary_nid,
            clarification=ClarificationPrompt(
                reason_code="MISSING_CONJUNCTION_EVENT",
                message="Please specify a conjunction_event_id or run a screening first to analyze a conjunction or its risk.",
                missing_parameters=("conjunction_event_id",),
            ),
            routing_source=routing_src,
        )

    if intent in (DecisionIntent.MANEUVER_ANALYSIS, DecisionIntent.SECONDARY_SCREENING) and not man_ids:
        if _NEW_CALC_RE.search(q):
            return RoutingResolution(
                intent=DecisionIntent.CLARIFICATION_NEEDED,
                resolved_entities=tuple(entities),
                primary_norad_id=primary_nid,
                conjunction_event_id=conj_id,
                clarification=ClarificationPrompt(
                    reason_code="EXPLICIT_MANEUVER_PARAMETERS_REQUIRED",
                    message="Running a new maneuver assessment requires explicit_calculation with action='assess_maneuver' and burn window parameters.",
                    missing_parameters=("explicit_calculation", "burn_window_minutes"),
                ),
                routing_source=routing_src,
            )
        return RoutingResolution(
            intent=DecisionIntent.CLARIFICATION_NEEDED,
            resolved_entities=tuple(entities),
            primary_norad_id=primary_nid,
            conjunction_event_id=conj_id,
            clarification=ClarificationPrompt(
                reason_code="MISSING_MANEUVER_RESULT",
                message="Please provide a maneuver_result_id (or select an existing maneuver assessment) to analyze maneuvers or secondary screening.",
                missing_parameters=("maneuver_result_id",),
            ),
            routing_source=routing_src,
        )

    if intent == DecisionIntent.MANEUVER_COMPARISON and len(man_ids) < 2:
        return RoutingResolution(
            intent=DecisionIntent.CLARIFICATION_NEEDED,
            resolved_entities=tuple(entities),
            primary_norad_id=primary_nid,
            conjunction_event_id=conj_id,
            maneuver_result_ids=man_ids,
            clarification=ClarificationPrompt(
                reason_code="INSUFFICIENT_MANEUVER_CANDIDATES",
                message="Maneuver comparison requires at least two maneuver_result_ids.",
                missing_parameters=("explicit_maneuver_result_ids",),
            ),
            routing_source=routing_src,
        )

    if intent == DecisionIntent.FOLLOW_UP_CONTEXT:
        if other_sat_requested and primary_nid:
            intent = DecisionIntent.SATELLITE_IDENTIFICATION
        elif man_ids:
            intent = DecisionIntent.MANEUVER_ANALYSIS
        elif conj_id:
            intent = DecisionIntent.CONJUNCTION_ANALYSIS
        elif primary_nid:
            intent = DecisionIntent.SATELLITE_IDENTIFICATION
        else:
            intent = DecisionIntent.GENERAL_SCIENTIFIC

    return RoutingResolution(
        intent=intent,
        resolved_entities=tuple(entities),
        primary_norad_id=primary_nid,
        secondary_norad_id=secondary_nid,
        conjunction_event_id=conj_id,
        dataset_id=dataset_id,
        maneuver_result_ids=man_ids,
        clear_dependent_conjunction=clear_conj,
        clear_dependent_maneuver=clear_man,
        routing_source=routing_src,
    )
