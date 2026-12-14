from dataclasses import dataclass
from datetime import datetime, timezone
import math
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.models.collision import ConjunctionEvent, ScreeningCompleteness
from app.models.grounded_ai import (
    ContextProvenance,
    DataOriginKind,
    GroundedContextSelection,
    GroundedEvidenceRecord,
    GroundedGenerationRequest,
    GroundedScenario,
    PhysicsCompletenessState,
    TrustedFact,
)
from app.models.knowledge_base_retrieval import (
    CitationRecord,
    EvidenceSufficiencyState,
    KnowledgeRetrievalRequest,
    KnowledgeRetrievalResponse,
    RetrievalMode,
)
from app.models.llm import AIErrorCode
from app.models.maneuver import ManeuverCapabilityStatus
from app.models.satellite import DataFreshness
from app.models.secondary_screening import (
    FinalAssessmentStatus,
    FinalManeuverAssessmentResponse,
    PublicManeuverOptimizeResponse,
    PublicResultEnvelope,
    SecondaryScreeningResult,
)
from app.services import (
    collision_service,
    kb_retrieval_service,
    orbit_service,
    risk_service,
    satellite_service,
    secondary_screening_service,
)


class ContextResolutionError(Exception):
    def __init__(
        self,
        code: AIErrorCode,
        message: str,
        completeness: PhysicsCompletenessState = PhysicsCompletenessState.UNAVAILABLE,
        limitations: Tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.completeness = completeness
        self.limitations = limitations


@dataclass(frozen=True)
class ResolvedPhysicsContext:
    facts: Tuple[TrustedFact, ...]
    authoritative_summary: Dict[str, Any]
    completeness: PhysicsCompletenessState
    provenance: ContextProvenance
    required_warnings: Tuple[str, ...]
    limitations: Tuple[str, ...]
    missing_information: Tuple[str, ...]
    lease_id: Optional[str] = None
    evidence_id: Optional[str] = None
    revalidation_meta: Optional[Dict[str, Any]] = None


def _map_data_origin(status_str: Optional[str], freshness: Optional[DataFreshness]) -> DataOriginKind:
    s = (status_str or "").strip().lower()
    if s == "live":
        return DataOriginKind.LIVE
    if s == "demonstration":
        return DataOriginKind.FIXED_DEMONSTRATION
    if s in ("persisted", "stale") or freshness in (DataFreshness.FRESH, DataFreshness.STALE):
        return DataOriginKind.PERSISTED_OR_STALE
    return DataOriginKind.UNAVAILABLE


def _fact(
    facts: List[TrustedFact],
    category: str,
    label: str,
    value: Any,
    source_service: str,
    unit: Optional[str] = None,
    numeric_value: Optional[float] = None,
    timestamp_utc: Optional[datetime] = None,
    norad_id: Optional[int] = None,
) -> None:
    fid = f"F{len(facts) + 1}"
    facts.append(
        TrustedFact(
            fact_id=fid,
            category=category,
            label=label,
            value=str(value),
            unit=unit,
            numeric_value=numeric_value,
            timestamp_utc=timestamp_utc,
            norad_id=norad_id,
            source_service=source_service,
        )
    )


def _resolve_satellite_context(sel: GroundedContextSelection) -> ResolvedPhysicsContext:
    assert sel.norad_id is not None
    rec = satellite_service.get_satellite_by_norad_id(sel.norad_id)
    if rec is None:
        raise ContextResolutionError(
            AIErrorCode.RESULT_NOT_FOUND,
            f"Satellite NORAD {sel.norad_id} was not found in the active catalog.",
            completeness=PhysicsCompletenessState.UNAVAILABLE,
        )
    facts: List[TrustedFact] = []
    warns: List[str] = []
    lims: List[str] = [
        "Satellite state is propagated with SGP4 from CelesTrak GP/OMM elements and is not operational telemetry."
    ]
    _fact(facts, "satellite", "NORAD Catalog ID", rec.norad_cat_id, "satellite_service", norad_id=rec.norad_cat_id)
    _fact(facts, "satellite", "Object Name", rec.object_name, "satellite_service", norad_id=rec.norad_cat_id)
    _fact(facts, "satellite", "Category", rec.category.value, "satellite_service", norad_id=rec.norad_cat_id)
    if rec.epoch:
        _fact(facts, "satellite", "Orbital Epoch (UTC)", rec.epoch, "satellite_service", norad_id=rec.norad_cat_id)
    _fact(
        facts,
        "satellite",
        "Catalog Retrieval Timestamp (UTC)",
        rec.retrieved_at.isoformat(),
        "satellite_service",
        timestamp_utc=rec.retrieved_at,
        norad_id=rec.norad_cat_id,
    )
    _fact(facts, "satellite", "Catalog Freshness", rec.freshness.value, "satellite_service", norad_id=rec.norad_cat_id)
    _fact(
        facts,
        "satellite",
        "Orbital Inclination",
        f"{rec.inclination:.3f}",
        "satellite_service",
        unit="deg",
        numeric_value=rec.inclination,
        norad_id=rec.norad_cat_id,
    )

    missing_info: List[str] = []
    perigee_km: Optional[float] = None
    apogee_km: Optional[float] = None
    if (
        rec.mean_motion is not None
        and rec.mean_motion > 0.0
        and rec.eccentricity is not None
        and 0.0 <= rec.eccentricity < 1.0
    ):
        n_rad_s = rec.mean_motion * 2.0 * math.pi / 86400.0
        a_km = (398600.4418 / (n_rad_s * n_rad_s)) ** (1.0 / 3.0)
        perigee_km = a_km * (1.0 - rec.eccentricity) - 6378.137
        apogee_km = a_km * (1.0 + rec.eccentricity) - 6378.137
        _fact(
            facts,
            "satellite",
            "Estimated Perigee Altitude",
            f"{perigee_km:.3f}",
            "satellite_service",
            unit="km",
            numeric_value=perigee_km,
            norad_id=rec.norad_cat_id,
        )
        _fact(
            facts,
            "satellite",
            "Estimated Apogee Altitude",
            f"{apogee_km:.3f}",
            "satellite_service",
            unit="km",
            numeric_value=apogee_km,
            norad_id=rec.norad_cat_id,
        )
    else:
        missing_info.append("Perigee and apogee altitudes are unavailable from OMM orbital elements.")

    completeness = PhysicsCompletenessState.PARTIAL
    origin = DataOriginKind.PERSISTED_OR_STALE
    ref_time: Optional[datetime] = None
    wgs84_alt_km: Optional[float] = None
    try:
        pos_resp = orbit_service.calculate_single_position(sel.norad_id)
        completeness = PhysicsCompletenessState.COMPLETE
        origin = _map_data_origin(pos_resp.data_source_status, pos_resp.freshness)
        ref_time = pos_resp.calculation_timestamp_utc
        wgs84_alt_km = pos_resp.geographic.altitude_km
        warns.extend(pos_resp.warnings)
        _fact(
            facts,
            "satellite",
            "Propagation Reference Time (UTC)",
            pos_resp.calculation_timestamp_utc.isoformat(),
            "orbit_service",
            timestamp_utc=pos_resp.calculation_timestamp_utc,
            norad_id=rec.norad_cat_id,
        )
        _fact(
            facts,
            "satellite",
            "GCRS Speed",
            f"{pos_resp.velocity.speed_km_s:.6f}",
            "orbit_service",
            unit="km/s",
            numeric_value=pos_resp.velocity.speed_km_s,
            norad_id=rec.norad_cat_id,
        )
        _fact(
            facts,
            "satellite",
            "WGS84 Altitude",
            f"{pos_resp.geographic.altitude_km:.3f}",
            "orbit_service",
            unit="km",
            numeric_value=pos_resp.geographic.altitude_km,
            norad_id=rec.norad_cat_id,
        )
    except Exception as exc:
        warns.append(f"ORBIT_PROPAGATION_UNAVAILABLE:{type(exc).__name__}")

    prov = ContextProvenance(
        data_origin=origin,
        data_freshness=rec.freshness.value,
        evaluation_reference_time_utc=ref_time,
        snapshot_valid_at_assembly=True,
    )
    auth_sum = {
        "norad_id": rec.norad_cat_id,
        "object_name": rec.object_name,
        "freshness": rec.freshness.value,
        "data_origin": origin.value,
        "inclination_deg": rec.inclination,
        "wgs84_altitude_km": wgs84_alt_km,
        "perigee_altitude_km": perigee_km,
        "apogee_altitude_km": apogee_km,
    }
    return ResolvedPhysicsContext(
        facts=tuple(facts),
        authoritative_summary=auth_sum,
        completeness=completeness,
        provenance=prov,
        required_warnings=tuple(dict.fromkeys(warns)),
        limitations=tuple(lims),
        missing_information=tuple(missing_info),
        revalidation_meta={"kind": "satellite", "norad_id": rec.norad_cat_id},
    )


def _append_conjunction_facts(
    facts: List[TrustedFact],
    event: ConjunctionEvent,
    completeness: ScreeningCompleteness,
) -> None:
    _fact(facts, "conjunction", "Conjunction Event ID", event.event_id, "collision_service")
    _fact(facts, "conjunction", "Dataset ID", event.dataset_id, "collision_service")
    _fact(
        facts,
        "conjunction",
        "Primary Object",
        f"{event.object_a.object_name} (NORAD {event.object_a.norad_cat_id})",
        "collision_service",
        norad_id=event.object_a.norad_cat_id,
    )
    _fact(
        facts,
        "conjunction",
        "Secondary Object",
        f"{event.object_b.object_name} (NORAD {event.object_b.norad_cat_id})",
        "collision_service",
        norad_id=event.object_b.norad_cat_id,
    )
    _fact(
        facts,
        "conjunction",
        "Time of Closest Approach (TCA UTC)",
        event.tca_utc.isoformat(),
        "collision_service",
        timestamp_utc=event.tca_utc,
    )
    _fact(
        facts,
        "conjunction",
        "Predicted Minimum Separation",
        f"{event.minimum_separation_km:.6f}",
        "collision_service",
        unit="km",
        numeric_value=event.minimum_separation_km,
    )
    _fact(
        facts,
        "conjunction",
        "Relative Speed at TCA",
        f"{event.relative_speed_km_s:.6f}",
        "collision_service",
        unit="km/s",
        numeric_value=event.relative_speed_km_s,
    )
    _fact(
        facts,
        "conjunction",
        "Time Until TCA",
        f"{event.time_until_tca_seconds:.2f}",
        "collision_service",
        unit="s",
        numeric_value=event.time_until_tca_seconds,
    )
    _fact(facts, "conjunction", "Refinement Status", event.refinement_status, "collision_service")
    _fact(facts, "conjunction", "Screening Completeness", completeness.value, "collision_service")


def _resolve_conjunction_or_risk_context(
    sel: GroundedContextSelection,
    include_risk: bool,
    cancel_box: Optional[Dict[str, Any]] = None,
) -> ResolvedPhysicsContext:
    assert sel.conjunction_event_id is not None
    try:
        event, sc_comp = collision_service.resolve_trusted_conjunction_by_id(
            sel.conjunction_event_id,
            dataset_id=sel.dataset_id,
        )
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "dataset" in low and "mismatch" in low:
            raise ContextResolutionError(AIErrorCode.CROSS_DATASET_MISMATCH, msg) from exc
        raise ContextResolutionError(AIErrorCode.RESULT_NOT_FOUND, msg) from exc

    if sel.dataset_id is not None and event.dataset_id != sel.dataset_id:
        raise ContextResolutionError(
            AIErrorCode.CROSS_DATASET_MISMATCH,
            f"Conjunction event {event.event_id} belongs to dataset {event.dataset_id}, not {sel.dataset_id}.",
            completeness=PhysicsCompletenessState.MISMATCHED,
        )
    if sel.norad_id is not None and sel.norad_id not in (
        event.object_a.norad_cat_id,
        event.object_b.norad_cat_id,
    ):
        raise ContextResolutionError(
            AIErrorCode.CROSS_OBJECT_MISMATCH,
            f"NORAD {sel.norad_id} is not part of conjunction event {event.event_id}.",
            completeness=PhysicsCompletenessState.MISMATCHED,
        )

    ev_record, lease_id = collision_service.acquire_trusted_conjunction_evidence(event)
    if cancel_box is not None:
        lock = cancel_box.get("lock")
        if lock is not None:
            with lock:
                if cancel_box.get("cancelled"):
                    collision_service.release_trusted_evidence_lease(lease_id)
                    raise ContextResolutionError(AIErrorCode.CANCELLED, "Context resolution cancelled.")
                cancel_box["lease_id"] = lease_id
    try:
        facts: List[TrustedFact] = []
        _append_conjunction_facts(facts, event, sc_comp)
        warns = list(event.warnings)
        lims = [
            "Predicted miss distance from SGP4 GP elements is not a collision probability (Pc) and lacks state covariance."
        ]
        auth_sum: Dict[str, Any] = {
            "conjunction_event_id": event.event_id,
            "dataset_id": event.dataset_id,
            "tca_utc": event.tca_utc.isoformat(),
            "minimum_separation_km": event.minimum_separation_km,
            "relative_speed_km_s": event.relative_speed_km_s,
            "screening_completeness": sc_comp.value,
        }

        if include_risk:
            risk_res = risk_service.assess_conjunction(
                event,
                screening_completeness=sc_comp,
                reference_time=ev_record.evaluation_reference_time_utc,
            )
            _fact(
                facts,
                "risk",
                "Deterministic Risk Priority Score",
                f"{risk_res.risk_score:.2f}",
                "risk_service",
                unit="risk_priority_score_0_to_100",
                numeric_value=risk_res.risk_score,
            )
            _fact(facts, "risk", "Risk Classification", risk_res.risk_classification.value, "risk_service")
            _fact(
                facts,
                "risk",
                "Data Confidence Level",
                risk_res.data_confidence.confidence_level.value,
                "risk_service",
            )
            _fact(
                facts,
                "risk",
                "Recommended Monitoring Action",
                f"{risk_res.recommended_action.action_code}: {risk_res.recommended_action.summary}",
                "risk_service",
            )
            _fact(
                facts,
                "risk",
                "Risk Score Components (Sep / Urgency / RelVel)",
                f"{risk_res.score_contributions.separation_score:.2f} / "
                f"{risk_res.score_contributions.urgency_score:.2f} / "
                f"{risk_res.score_contributions.relative_velocity_score:.2f}",
                "risk_service",
                unit="score_components_0_to_100",
            )
            warns.extend(risk_res.warnings)
            lims.extend(risk_res.scientific_limitations)
            auth_sum["risk_score"] = risk_res.risk_score
            auth_sum["risk_classification"] = risk_res.risk_classification.value
            auth_sum["data_confidence"] = risk_res.data_confidence.confidence_level.value
            auth_sum["recommended_action_code"] = risk_res.recommended_action.action_code

        phys_comp = (
            PhysicsCompletenessState.COMPLETE
            if sc_comp == ScreeningCompleteness.COMPLETE
            else PhysicsCompletenessState.PARTIAL
        )
        origin = _map_data_origin(event.object_a.data_source_status, event.object_a.freshness)
        prov = ContextProvenance(
            dataset_id=ev_record.dataset_id,
            dataset_metadata_digest=ev_record.metadata_digest,
            data_origin=origin,
            data_freshness=event.object_a.freshness.value,
            evaluation_reference_time_utc=ev_record.evaluation_reference_time_utc,
            conjunction_event_id=event.event_id,
            evidence_lease_released=False,
            snapshot_valid_at_assembly=True,
        )
        return ResolvedPhysicsContext(
            facts=tuple(facts),
            authoritative_summary=auth_sum,
            completeness=phys_comp,
            provenance=prov,
            required_warnings=tuple(dict.fromkeys(warns)),
            limitations=tuple(dict.fromkeys(lims)),
            missing_information=("State covariance matrices and hard-body radius for Pc calculation.",),
            lease_id=lease_id,
            evidence_id=ev_record.evidence_id,
            revalidation_meta={
                "kind": "conjunction_evidence",
                "evidence_id": ev_record.evidence_id,
                "dataset_id": ev_record.dataset_id,
                "metadata_digest": ev_record.metadata_digest,
                "event_id": event.event_id,
                "tca_utc": event.tca_utc,
                "sep_km": event.minimum_separation_km,
                "norad_a": event.object_a.norad_cat_id,
                "norad_b": event.object_b.norad_cat_id,
            },
        )
    except Exception:
        collision_service.release_trusted_evidence_lease(lease_id)
        raise


def _resolve_maneuver_context(sel: GroundedContextSelection) -> ResolvedPhysicsContext:
    assert sel.maneuver_result_id is not None
    try:
        env: PublicResultEnvelope = secondary_screening_service.get_public_result(sel.maneuver_result_id)
    except KeyError as exc:
        raise ContextResolutionError(
            AIErrorCode.RESULT_NOT_FOUND,
            f"Maneuver/optimization result {sel.maneuver_result_id!r} was not found in this process.",
            completeness=PhysicsCompletenessState.UNAVAILABLE,
        ) from exc
    except Exception as exc:
        msg = str(exc)
        if "expired" in msg.lower():
            raise ContextResolutionError(
                AIErrorCode.RESULT_EXPIRED,
                msg,
                completeness=PhysicsCompletenessState.EXPIRED,
            ) from exc
        raise ContextResolutionError(AIErrorCode.RESULT_NOT_FOUND, msg) from exc

    now_utc = datetime.now(timezone.utc)
    if env.expires_at_utc <= now_utc:
        raise ContextResolutionError(
            AIErrorCode.RESULT_EXPIRED,
            f"Maneuver result {env.result_id!r} expired at {env.expires_at_utc.isoformat()}.",
            completeness=PhysicsCompletenessState.EXPIRED,
        )

    facts: List[TrustedFact] = []
    warns: List[str] = []
    lims: List[str] = [
        "All Kessler maneuver results are unverified_hypothetical simulations and never constitute operational burn commands or flight safety certification."
    ]
    auth_sum: Dict[str, Any] = {
        "maneuver_result_id": env.result_id,
        "result_type": env.result_type,
        "capability_status": ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL.value,
        "operationally_approved": False,
    }
    dataset_id: Optional[str] = None
    digest: Optional[str] = None
    conj_id: Optional[str] = sel.conjunction_event_id
    eval_ref: Optional[datetime] = None
    origin = DataOriginKind.PERSISTED_OR_STALE
    freshness_str: Optional[str] = None
    phys_comp = PhysicsCompletenessState.PARTIAL

    if env.final_assessment_result is not None:
        fa: FinalManeuverAssessmentResponse = env.final_assessment_result
        if sel.conjunction_event_id is not None and fa.conjunction_event_id != sel.conjunction_event_id:
            raise ContextResolutionError(
                AIErrorCode.CROSS_OBJECT_MISMATCH,
                f"Maneuver result {fa.result_id} corresponds to conjunction {fa.conjunction_event_id}, not {sel.conjunction_event_id}.",
                completeness=PhysicsCompletenessState.MISMATCHED,
            )
        if sel.dataset_id is not None and fa.dataset_id != sel.dataset_id:
            raise ContextResolutionError(
                AIErrorCode.CROSS_DATASET_MISMATCH,
                f"Maneuver result {fa.result_id} belongs to dataset {fa.dataset_id}, not {sel.dataset_id}.",
                completeness=PhysicsCompletenessState.MISMATCHED,
            )
        if sel.norad_id is not None and sel.norad_id not in (
            fa.original_catalog_encounter.object_a.norad_cat_id,
            fa.original_catalog_encounter.object_b.norad_cat_id,
        ):
            raise ContextResolutionError(
                AIErrorCode.CROSS_OBJECT_MISMATCH,
                f"NORAD {sel.norad_id} is not part of maneuver result {fa.result_id}.",
                completeness=PhysicsCompletenessState.MISMATCHED,
            )

        dataset_id = fa.dataset_id
        digest = fa.dataset_metadata_digest
        conj_id = fa.conjunction_event_id
        eval_ref = fa.evaluation_reference_time_utc
        origin = _map_data_origin(fa.data_source_status, fa.data_freshness)
        freshness_str = fa.data_freshness.value

        _fact(facts, "maneuver", "Maneuver Result ID", fa.result_id, "secondary_screening_service")
        _fact(facts, "maneuver", "Conjunction Event ID", fa.conjunction_event_id, "secondary_screening_service")
        target_nid = (
            fa.secondary_screening.target_norad_id
            if fa.secondary_screening is not None
            else (fa.search_evidence.requested.target_norad_id if fa.search_evidence is not None else None)
        )
        if target_nid is not None:
            enc = fa.original_catalog_encounter
            target_obj = enc.object_a if enc.object_a.norad_cat_id == target_nid else enc.object_b
            sec_obj = enc.object_b if target_obj is enc.object_a else enc.object_a
            _fact(
                facts,
                "maneuver",
                "Maneuver Target & Secondary Spacecraft",
                f"{target_obj.object_name} (NORAD {target_obj.norad_cat_id}) avoiding {sec_obj.object_name} (NORAD {sec_obj.norad_cat_id})",
                "secondary_screening_service",
            )
        _fact(facts, "maneuver", "Capability Status", fa.capability_status.value, "secondary_screening_service")
        _fact(facts, "maneuver", "Final Assessment Status", fa.final_status.value, "secondary_screening_service")
        _fact(facts, "optimization", "Optimization Status", fa.optimization_status.value, "secondary_screening_service")
        _fact(
            facts,
            "optimization",
            "Candidates Evaluated / Suitable",
            f"{fa.candidates_evaluated} / {fa.candidates_suitable}",
            "secondary_screening_service",
        )
        if fa.selected_burn_time_utc is not None:
            _fact(
                facts,
                "maneuver",
                "Selected Burn Time (UTC)",
                fa.selected_burn_time_utc.isoformat(),
                "secondary_screening_service",
                timestamp_utc=fa.selected_burn_time_utc,
            )
        if fa.selected_delta_v is not None:
            _fact(
                facts,
                "maneuver",
                "Selected Delta-V Magnitude",
                f"{fa.selected_delta_v.magnitude_m_s:.4f}",
                "secondary_screening_service",
                unit="m/s",
                numeric_value=fa.selected_delta_v.magnitude_m_s,
            )
            _fact(
                facts,
                "maneuver",
                "Selected RTN Impulse (R, T, N)",
                f"({fa.selected_delta_v.radial_m_s:.4f}, "
                f"{fa.selected_delta_v.along_track_m_s:.4f}, "
                f"{fa.selected_delta_v.cross_track_m_s:.4f})",
                "secondary_screening_service",
                unit="m/s",
            )
        if fa.representation_consistent_improvement_km is not None:
            _fact(
                facts,
                "maneuver",
                "Representation-Consistent Separation Improvement",
                f"{fa.representation_consistent_improvement_km:.6f}",
                "secondary_screening_service",
                unit="km",
                numeric_value=fa.representation_consistent_improvement_km,
            )
        if fa.candidate_suitability is not None:
            _fact(facts, "maneuver", "Candidate Suitability", fa.candidate_suitability.value, "secondary_screening_service")
        if fa.model_disagreement is not None:
            _fact(
                facts,
                "maneuver",
                "Model Disagreement Status",
                fa.model_disagreement.status.value,
                "secondary_screening_service",
            )
        if fa.secondary_screening is not None:
            _fact(
                facts,
                "secondary_screening",
                "Secondary Screening Completeness",
                fa.secondary_screening.completeness,
                "secondary_screening_service",
            )
            _fact(
                facts,
                "secondary_screening",
                "Newly Introduced / Worsened Encounters",
                f"{len(fa.newly_introduced_encounters)} / {len(fa.worsened_existing_encounters)}",
                "secondary_screening_service",
            )

        warns.extend(fa.warnings)
        warns.extend(fa.reason_codes)
        lims.extend(fa.scientific_limitations)
        phys_comp = (
            PhysicsCompletenessState.COMPLETE
            if fa.assessment_completeness in ("complete", "first_acceptable_selected", "complete_multi_finalist")
            and fa.screening_completeness == ScreeningCompleteness.COMPLETE
            and (fa.secondary_screening is None or fa.secondary_screening.completeness == "complete")
            else PhysicsCompletenessState.PARTIAL
        )
        recon_ok = fa.secondary_screening is None or bool(fa.secondary_screening.reconstruction_consistency_passed)
        sec_comp_ok = fa.secondary_screening is None or fa.secondary_screening.completeness == "complete"
        suit_ok = fa.candidate_suitability is None or fa.candidate_suitability.value == "suitable_for_further_assessment"
        scr_comp_ok = fa.screening_completeness == ScreeningCompleteness.COMPLETE
        auth_sum.update(
            {
                "final_status": fa.final_status.value,
                "optimization_status": fa.optimization_status.value,
                "candidate_suitability": fa.candidate_suitability.value if fa.candidate_suitability else None,
                "assessment_completeness": fa.assessment_completeness,
                "reconstruction_consistent": recon_ok,
                "modeled_constraints_met": bool(
                    fa.final_status == FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS
                    and (fa.secondary_screening is None or fa.secondary_screening.conflict_count == 0)
                    and recon_ok
                    and sec_comp_ok
                    and suit_ok
                    and scr_comp_ok
                ),
            }
        )
    elif env.optimization_result is not None:
        opt: PublicManeuverOptimizeResponse = env.optimization_result
        _fact(facts, "optimization", "Optimization Result ID", opt.result_id, "secondary_screening_service")
        _fact(facts, "optimization", "Optimization Status", opt.status.value, "secondary_screening_service")
        _fact(
            facts,
            "optimization",
            "Candidates Evaluated / Suitable",
            f"{opt.candidates_evaluated} / {opt.candidates_suitable}",
            "secondary_screening_service",
        )
        warns.extend(opt.warnings)
        lims.extend(opt.scientific_limitations)
        auth_sum["optimization_status"] = opt.status.value
        auth_sum["modeled_constraints_met"] = False
    elif env.secondary_screening_result is not None:
        sec: SecondaryScreeningResult = env.secondary_screening_result
        _fact(facts, "secondary_screening", "Secondary Screening Completeness", sec.completeness, "secondary_screening_service")
        _fact(facts, "secondary_screening", "Safe Under Secondary Criteria", str(sec.is_safe_under_secondary_criteria), "secondary_screening_service")
        warns.extend(sec.warnings)
        lims.extend(sec.scientific_limitations)
        auth_sum["modeled_constraints_met"] = False

    prov = ContextProvenance(
        dataset_id=dataset_id,
        dataset_metadata_digest=digest,
        data_origin=origin,
        data_freshness=freshness_str,
        evaluation_reference_time_utc=eval_ref,
        conjunction_event_id=conj_id,
        maneuver_result_id=env.result_id,
        snapshot_valid_at_assembly=True,
    )
    return ResolvedPhysicsContext(
        facts=tuple(facts),
        authoritative_summary=auth_sum,
        completeness=phys_comp,
        provenance=prov,
        required_warnings=tuple(dict.fromkeys(warns)),
        limitations=tuple(dict.fromkeys(lims)),
        missing_information=(),
        revalidation_meta={"kind": "public_result", "result_id": env.result_id},
    )


def resolve_physics_context(
    sel: GroundedContextSelection,
    cancel_box: Optional[Dict[str, Any]] = None,
) -> ResolvedPhysicsContext:
    if sel.scenario == GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION:
        return ResolvedPhysicsContext(
            facts=(),
            authoritative_summary={"scenario": sel.scenario.value},
            completeness=PhysicsCompletenessState.UNAVAILABLE,
            provenance=ContextProvenance(data_origin=DataOriginKind.UNAVAILABLE, snapshot_valid_at_assembly=True),
            required_warnings=(),
            limitations=("No spacecraft telemetry or deterministic physics results are attached to this general explanation.",),
            missing_information=(),
        )
    if sel.scenario == GroundedScenario.SATELLITE_EXPLANATION:
        return _resolve_satellite_context(sel)
    if sel.scenario == GroundedScenario.CONJUNCTION_INTERPRETATION:
        return _resolve_conjunction_or_risk_context(sel, include_risk=False, cancel_box=cancel_box)
    if sel.scenario == GroundedScenario.RISK_ASSESSMENT_INTERPRETATION:
        return _resolve_conjunction_or_risk_context(sel, include_risk=True, cancel_box=cancel_box)
    if sel.scenario in (
        GroundedScenario.MANEUVER_RESULT_INTERPRETATION,
        GroundedScenario.OPTIMIZATION_SECONDARY_INTERPRETATION,
    ):
        return _resolve_maneuver_context(sel)
    raise ContextResolutionError(AIErrorCode.INVALID_CONFIGURATION, f"Unsupported scenario: {sel.scenario}")


def release_physics_context(resolved: Optional[ResolvedPhysicsContext]) -> bool:
    if resolved is None or resolved.lease_id is None:
        return True
    return collision_service.release_trusted_evidence_lease(resolved.lease_id)


def revalidate_context_before_publish(
    resolved: ResolvedPhysicsContext,
    allow_historical_snapshot: bool,
) -> Tuple[bool, Optional[str], bool]:
    meta = resolved.revalidation_meta
    if not meta:
        return True, None, True
    kind = meta.get("kind")
    if kind == "public_result":
        rid = str(meta["result_id"])
        try:
            env = secondary_screening_service.get_public_result(rid)
            if env.expires_at_utc <= datetime.now(timezone.utc):
                if allow_historical_snapshot:
                    return True, "HISTORICAL_SNAPSHOT_PRESERVED_AFTER_EXPIRY", False
                return False, f"Result {rid!r} expired before response publication.", False
            return True, None, True
        except Exception as exc:
            return False, f"Result {rid!r} became unavailable or failed authenticity check before publication: {exc}", False
    if kind == "conjunction_evidence":
        try:
            collision_service.verify_trusted_conjunction_evidence(
                evidence_id=str(meta["evidence_id"]),
                expected_dataset_id=str(meta["dataset_id"]),
                expected_metadata_digest=str(meta["metadata_digest"]),
                expected_event_id=str(meta["event_id"]),
                expected_tca_utc=meta["tca_utc"],
                expected_sep_km=float(meta["sep_km"]),
                target_norad_id=int(meta["norad_a"]),
                secondary_norad_id=int(meta["norad_b"]),
            )
            return True, None, True
        except Exception as exc:
            return False, f"Conjunction evidence failed authenticity revalidation before publication: {exc}", False
    if kind == "satellite":
        rec = satellite_service.get_satellite_by_norad_id(int(meta["norad_id"]))
        if rec is None:
            return False, f"Satellite {meta['norad_id']} is no longer present in catalog.", False
    return True, None, True


def build_deterministic_rag_query(request: GroundedGenerationRequest) -> str:
    sel = request.context_selection
    if sel.rag_query_override:
        return sel.rag_query_override.strip()
    sc = sel.scenario
    q_clean = " ".join(request.user_query.strip().split())[:240]
    if sc == GroundedScenario.GENERAL_SCIENTIFIC_EXPLANATION:
        return q_clean
    if sc == GroundedScenario.SATELLITE_EXPLANATION:
        return f"SGP4 orbital elements TLE epoch propagation accuracy {q_clean}"
    if sc == GroundedScenario.CONJUNCTION_INTERPRETATION:
        return f"conjunction assessment TCA miss distance relative velocity screening {q_clean}"
    if sc == GroundedScenario.RISK_ASSESSMENT_INTERPRETATION:
        return f"probability of collision Pc deterministic risk score covariance realism NASA CARA {q_clean}"
    return f"collision avoidance maneuver delta-v RTN secondary conjunction screening {q_clean}"


def retrieve_scientific_evidence(
    request: GroundedGenerationRequest,
    retrieval_fn: Optional[Callable[[KnowledgeRetrievalRequest], KnowledgeRetrievalResponse]] = None,
) -> Tuple[
    Tuple[GroundedEvidenceRecord, ...],
    Tuple[CitationRecord, ...],
    EvidenceSufficiencyState,
    Optional[str],
    Optional[str],
    Optional[str],
    Tuple[str, ...],
]:
    sel = request.context_selection
    if not sel.include_rag_evidence or sel.max_evidence_items == 0:
        return (), (), EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE, None, None, None, ("RAG_EVIDENCE_SKIPPED_BY_REQUEST",)

    rag_q = build_deterministic_rag_query(request)
    req = KnowledgeRetrievalRequest(
        query=rag_q,
        top_k=max(1, min(10, sel.max_evidence_items)),
        mode=RetrievalMode.HYBRID_RERANKED,
        include_diagnostics=False,
    )
    fn = retrieval_fn if retrieval_fn is not None else kb_retrieval_service.retrieve_evidence
    try:
        resp = fn(req)
    except kb_retrieval_service.RetrievalSaturationError as exc:
        return (), (), EvidenceSufficiencyState.KNOWLEDGE_BASE_UNAVAILABLE, None, None, None, (f"RETRIEVAL_OVERLOADED:{exc}",)
    except Exception as exc:
        return (), (), EvidenceSufficiencyState.KNOWLEDGE_BASE_UNAVAILABLE, None, None, None, (f"RETRIEVAL_UNAVAILABLE:{exc}",)

    records: List[GroundedEvidenceRecord] = []
    citations: List[CitationRecord] = []
    for idx, item in enumerate(resp.evidence_items, start=1):
        cit = item.citation
        records.append(
            GroundedEvidenceRecord(
                evidence_ref_id=f"E{idx}",
                chunk_id=cit.chunk_id,
                doc_id=cit.doc_id,
                doc_title=cit.doc_title,
                source_authority=cit.source_authority,
                page_start=cit.page_start,
                page_end=cit.page_end,
                heading_path=cit.heading_path,
                official_url=cit.official_url,
                supporting_text=cit.supporting_text,
                corpus_version=cit.corpus_version,
                processing_id=cit.processing_id,
                index_id=cit.index_id,
                chunk_content_hash=cit.chunk_content_hash,
                is_internal_implementation_evidence=cit.is_internal_implementation_evidence,
                usage_permissions=cit.usage_permissions,
            )
        )
        citations.append(cit)

    return (
        tuple(records),
        tuple(citations),
        resp.sufficiency_state,
        resp.corpus_version,
        resp.index_id,
        resp.ranking_config_id,
        resp.warnings,
    )
