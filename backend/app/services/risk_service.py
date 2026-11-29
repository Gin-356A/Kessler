import math
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

from app import config
from app.models.collision import (
    ConjunctionEvent,
    ConjunctionObjectState,
    ScreeningCompleteness,
    ScreeningSummary,
)
from app.models.risk import (
    BatchRiskAssessmentResponse,
    BatchRiskAssessmentSummary,
    ConjunctionRiskAssessment,
    DataConfidenceAssessment,
    DataConfidenceLevel,
    RecommendedAction,
    RiskComponentContributions,
    RiskLevel,
)
from app.models.satellite import DataFreshness
from app.services.orbit_service import InvalidParametersError, normalize_utc_timestamp

RISK_ALGORITHM_VERSION = "4.1.0"
MIN_SEPARATION_DOMINANCE_WEIGHT = 75.0
_RECOGNIZED_SOURCES = frozenset({"live", "persisted", "demonstration", "stale", "unavailable"})
_RECOGNIZED_REFINEMENT_STATUSES = frozenset({"converged", "flat_minimum", "max_iterations"})

_SCIENTIFIC_LIMITATIONS: Tuple[str, ...] = (
    "Heuristic separation-dominant priority score (0-100) is not a calibrated collision probability (Pc).",
    "Public CelesTrak GP/OMM elements and SGP4 propagation omit covariance matrices and physical object dimensions.",
    "A low heuristic score does not guarantee physical safety; stale or incomplete data degrades confidence without lowering severity.",
    "Assessments are preliminary situational-awareness indicators and do not constitute spacecraft maneuver commands.",
)


def _validate_finite_non_negative(value: float, name: str) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise InvalidParametersError(f"{name} must be finite and >= 0.0, got {value!r}.")
    return float(value)


def _validate_finite_positive(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise InvalidParametersError(f"{name} must be finite and > 0.0, got {value!r}.")
    return float(value)


def _validate_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise InvalidParametersError(f"{name} must be finite, got {value!r}.")
    return float(value)


def _normalize_separation_dominant_weights() -> Tuple[float, float, float]:
    raw_sep = _validate_finite_non_negative(config.RISK_WEIGHT_SEPARATION, "RISK_WEIGHT_SEPARATION")
    raw_urg = _validate_finite_non_negative(config.RISK_WEIGHT_URGENCY, "RISK_WEIGHT_URGENCY")
    raw_vel = _validate_finite_non_negative(config.RISK_WEIGHT_VELOCITY, "RISK_WEIGHT_VELOCITY")

    max_w = max(raw_sep, raw_urg, raw_vel)
    if max_w <= 0.0:
        raise InvalidParametersError("Configured risk weights must sum to a positive value.")

    s_sep = raw_sep / max_w
    s_urg = raw_urg / max_w
    s_vel = raw_vel / max_w
    s_sum = s_sep + s_urg + s_vel

    w_sep = (s_sep / s_sum) * 100.0
    w_urg = (s_urg / s_sum) * 100.0
    w_vel = (s_vel / s_sum) * 100.0

    if w_sep < MIN_SEPARATION_DOMINANCE_WEIGHT:
        rem = 100.0 - MIN_SEPARATION_DOMINANCE_WEIGHT
        sub_sum = w_urg + w_vel
        w_sep = MIN_SEPARATION_DOMINANCE_WEIGHT
        if sub_sum > 0.0:
            w_urg = (w_urg / sub_sum) * rem
            w_vel = (w_vel / sub_sum) * rem
        else:
            w_urg = 0.6 * rem
            w_vel = 0.4 * rem

    return w_sep, w_urg, w_vel


def _validate_runtime_thresholds() -> Tuple[float, float, float, float, float, float]:
    sep_scale = _validate_finite_positive(config.RISK_SEPARATION_SCALE_KM, "RISK_SEPARATION_SCALE_KM")
    urg_half = _validate_finite_positive(config.RISK_URGENCY_HALF_LIFE_HOURS, "RISK_URGENCY_HALF_LIFE_HOURS")
    vel_half = _validate_finite_positive(config.RISK_VELOCITY_HALF_KM_S, "RISK_VELOCITY_HALF_KM_S")
    t_mod = _validate_finite(config.RISK_THRESHOLD_MODERATE, "RISK_THRESHOLD_MODERATE")
    t_high = _validate_finite(config.RISK_THRESHOLD_HIGH, "RISK_THRESHOLD_HIGH")
    t_crit = _validate_finite(config.RISK_THRESHOLD_CRITICAL, "RISK_THRESHOLD_CRITICAL")
    if not (0.0 < t_mod < t_high < t_crit <= 100.0):
        raise InvalidParametersError("Risk thresholds must satisfy 0 < MODERATE < HIGH < CRITICAL <= 100.")
    return sep_scale, urg_half, vel_half, t_mod, t_high, t_crit


def _validate_object_state(obj: ConjunctionObjectState, label: str) -> None:
    if obj.orbital_element_age_at_tca_seconds is not None:
        _validate_finite(obj.orbital_element_age_at_tca_seconds, f"{label}.orbital_element_age_at_tca_seconds")
    for comp_name, comp_val in (
        ("x_km", obj.position_gcrs_km.x_km),
        ("y_km", obj.position_gcrs_km.y_km),
        ("z_km", obj.position_gcrs_km.z_km),
        ("vx_km_s", obj.velocity_gcrs_km_s.vx_km_s),
        ("vy_km_s", obj.velocity_gcrs_km_s.vy_km_s),
        ("vz_km_s", obj.velocity_gcrs_km_s.vz_km_s),
        ("speed_km_s", obj.velocity_gcrs_km_s.speed_km_s),
    ):
        if not math.isfinite(comp_val):
            raise InvalidParametersError(f"{label}.{comp_name} must be finite, got {comp_val!r}.")


def _evaluate_data_confidence(
    event: ConjunctionEvent,
    screening_completeness: Optional[ScreeningCompleteness],
) -> Tuple[DataConfidenceAssessment, List[str]]:
    missing_fields: List[str] = []
    uncertainty_factors: List[str] = []
    warnings: List[str] = []

    obj_a = event.object_a
    obj_b = event.object_b

    has_missing_epoch = False
    has_missing_age = False
    has_unavailable_source = False
    has_unrecognized_source = False

    for tag, obj in (("object_a", obj_a), ("object_b", obj_b)):
        if obj.orbital_epoch_utc is None or not obj.orbital_epoch_utc.strip():
            missing_fields.append(f"{tag}.orbital_epoch_utc")
            has_missing_epoch = True
        if obj.orbital_element_age_at_tca_seconds is None:
            missing_fields.append(f"{tag}.orbital_element_age_at_tca_seconds")
            has_missing_age = True
        src_norm = obj.data_source_status.strip().lower()
        if src_norm == "unavailable":
            missing_fields.append(f"{tag}.data_source_status")
            has_unavailable_source = True
        elif src_norm not in _RECOGNIZED_SOURCES:
            has_unrecognized_source = True
            uncertainty_factors.append(f"{tag} reports unrecognized data_source_status '{obj.data_source_status}'.")

    if event.achieved_tolerance_seconds is None:
        missing_fields.append("achieved_tolerance_seconds")
    if screening_completeness is None:
        missing_fields.append("screening_completeness")

    ages = [
        abs(age)
        for age in (obj_a.orbital_element_age_at_tca_seconds, obj_b.orbital_element_age_at_tca_seconds)
        if age is not None
    ]
    max_age_sec = max(ages) if ages else None

    freshness_order = {
        DataFreshness.FRESH: 0,
        DataFreshness.STALE: 1,
        DataFreshness.UNKNOWN: 2,
    }
    worst_freshness = (
        obj_a.freshness
        if freshness_order[obj_a.freshness] >= freshness_order[obj_b.freshness]
        else obj_b.freshness
    )

    age_warn_sec = config.ORBIT_EPOCH_AGE_WARNING_DAYS * 86400.0
    severe_age_sec = max(age_warn_sec * 2.0, 14.0 * 86400.0)

    if screening_completeness == ScreeningCompleteness.FAILED:
        uncertainty_factors.append("Screening completeness is FAILED; dataset coverage could not be established.")
    elif screening_completeness == ScreeningCompleteness.PARTIAL:
        uncertainty_factors.append("Screening completeness is PARTIAL; some pairs or intervals were not fully screened.")
    elif screening_completeness is None:
        uncertainty_factors.append("Screening completeness metadata was not provided.")

    if worst_freshness == DataFreshness.UNKNOWN:
        uncertainty_factors.append("One or both objects have UNKNOWN orbital data freshness.")
    elif worst_freshness == DataFreshness.STALE:
        uncertainty_factors.append("One or both objects rely on STALE orbital elements.")

    if has_unavailable_source:
        uncertainty_factors.append("One or both objects report unavailable data source status.")

    if has_missing_epoch:
        uncertainty_factors.append("Orbital epoch timestamp is missing for one or both objects.")

    if has_missing_age:
        uncertainty_factors.append("Orbital element age at TCA is missing for one or both objects.")
    elif max_age_sec is not None:
        if max_age_sec > severe_age_sec:
            uncertainty_factors.append(
                f"Maximum orbital element age at TCA ({max_age_sec / 86400.0:.2f} days) exceeds {severe_age_sec / 86400.0:.0f}-day high-uncertainty threshold."
            )
        elif max_age_sec > age_warn_sec:
            uncertainty_factors.append(
                f"Maximum orbital element age at TCA ({max_age_sec / 86400.0:.2f} days) exceeds {config.ORBIT_EPOCH_AGE_WARNING_DAYS:.0f}-day warning threshold."
            )

    ref_status_norm = event.refinement_status.strip().lower()
    has_unrecognized_refinement = ref_status_norm not in _RECOGNIZED_REFINEMENT_STATUSES
    if has_unrecognized_refinement:
        uncertainty_factors.append(f"Unrecognized TCA refinement status '{event.refinement_status}'.")
    elif ref_status_norm != "converged":
        uncertainty_factors.append(
            f"TCA refinement status is '{event.refinement_status}' rather than 'converged'."
        )

    tol_target = config.COLLISION_REFINE_TOLERANCE_SECONDS
    has_excessive_tolerance = (
        event.achieved_tolerance_seconds is not None
        and event.achieved_tolerance_seconds > tol_target * 1.05
    )
    if has_excessive_tolerance:
        uncertainty_factors.append(
            f"Achieved TCA tolerance ({event.achieved_tolerance_seconds:.4f}s) exceeds target ({tol_target:.4f}s)."
        )

    if event.is_boundary_constrained:
        uncertainty_factors.append("TCA lies on a screening window boundary; true closest approach may fall outside the window.")

    if (
        screening_completeness == ScreeningCompleteness.FAILED
        or has_unavailable_source
        or has_unrecognized_source
        or has_unrecognized_refinement
        or worst_freshness == DataFreshness.UNKNOWN
        or has_missing_age
        or (has_missing_epoch and (max_age_sec is None or max_age_sec > age_warn_sec or worst_freshness != DataFreshness.FRESH))
    ):
        level = DataConfidenceLevel.INSUFFICIENT
        note = "Data quality is insufficient for reliable nominal separation confidence; treat severity estimate with heightened caution."
    elif (
        screening_completeness == ScreeningCompleteness.PARTIAL
        or worst_freshness == DataFreshness.STALE
        or has_missing_epoch
        or has_excessive_tolerance
        or (max_age_sec is not None and max_age_sec > severe_age_sec)
        or ref_status_norm != "converged"
    ):
        level = DataConfidenceLevel.LOW
        note = "Low data-quality confidence due to stale/partial inputs, missing epoch, or degraded TCA refinement."
    elif (
        screening_completeness is None
        or (max_age_sec is not None and max_age_sec > age_warn_sec)
        or event.is_boundary_constrained
        or obj_a.data_source_status.strip().lower() in {"persisted", "demonstration"}
        or obj_b.data_source_status.strip().lower() in {"persisted", "demonstration"}
        or event.achieved_tolerance_seconds is None
    ):
        level = DataConfidenceLevel.MEDIUM
        note = "Moderate data-quality confidence; inputs are valid SGP4 GP elements without calibrated covariance."
    else:
        level = DataConfidenceLevel.HIGH
        note = "High data-quality confidence for preliminary GP/SGP4 screening (still without covariance-based Pc)."

    if uncertainty_factors and level in {DataConfidenceLevel.INSUFFICIENT, DataConfidenceLevel.LOW}:
        warnings.append(
            f"Data confidence is {level.value}; uncertainty does not reduce assessed encounter priority."
        )

    for w in event.warnings:
        if w not in warnings:
            warnings.append(w)

    return (
        DataConfidenceAssessment(
            confidence_level=level,
            max_orbital_element_age_seconds=max_age_sec,
            worst_freshness=worst_freshness,
            screening_completeness=screening_completeness,
            refinement_status=event.refinement_status,
            achieved_tolerance_seconds=event.achieved_tolerance_seconds,
            is_boundary_constrained=event.is_boundary_constrained,
            missing_fields=missing_fields,
            uncertainty_factors=uncertainty_factors,
            confidence_note=note,
        ),
        warnings,
    )


def _classify_risk_level(
    score: float,
    t_mod: Optional[float] = None,
    t_high: Optional[float] = None,
    t_crit: Optional[float] = None,
) -> RiskLevel:
    m_thr = config.RISK_THRESHOLD_MODERATE if t_mod is None else t_mod
    h_thr = config.RISK_THRESHOLD_HIGH if t_high is None else t_high
    c_thr = config.RISK_THRESHOLD_CRITICAL if t_crit is None else t_crit
    if score >= c_thr:
        return RiskLevel.CRITICAL
    if score >= h_thr:
        return RiskLevel.HIGH
    if score >= m_thr:
        return RiskLevel.MODERATE
    return RiskLevel.LOW


def _build_recommended_action(
    risk_level: RiskLevel,
    confidence_level: DataConfidenceLevel,
    is_past: bool,
) -> Tuple[str, RecommendedAction]:
    if is_past:
        req_verif = confidence_level == DataConfidenceLevel.INSUFFICIENT
        req_val = confidence_level in {DataConfidenceLevel.INSUFFICIENT, DataConfidenceLevel.LOW}
        return (
            "historical_review",
            RecommendedAction(
                action_code="historical_review",
                urgency_tier="historical",
                requires_data_verification=req_verif,
                requires_additional_validation=req_val,
                summary="TCA has passed; retain for historical review rather than live operational action.",
            ),
        )

    if risk_level == RiskLevel.CRITICAL:
        if confidence_level in {DataConfidenceLevel.INSUFFICIENT, DataConfidenceLevel.LOW}:
            return (
                "immediate_escalation",
                RecommendedAction(
                    action_code="immediate_escalation_with_validation",
                    urgency_tier="immediate",
                    requires_data_verification=(confidence_level == DataConfidenceLevel.INSUFFICIENT),
                    requires_additional_validation=True,
                    summary="Immediate escalation required; retain urgency while verifying/refreshing degraded orbital inputs.",
                ),
            )
        return (
            "immediate_escalation",
            RecommendedAction(
                action_code="immediate_escalation",
                urgency_tier="immediate",
                requires_data_verification=False,
                requires_additional_validation=False,
                summary="Immediate escalation for close-approach review and downstream maneuver analysis.",
            ),
        )

    if risk_level == RiskLevel.HIGH:
        if confidence_level in {DataConfidenceLevel.INSUFFICIENT, DataConfidenceLevel.LOW}:
            return (
                "priority_monitoring",
                RecommendedAction(
                    action_code="priority_monitoring_with_validation",
                    urgency_tier="priority",
                    requires_data_verification=(confidence_level == DataConfidenceLevel.INSUFFICIENT),
                    requires_additional_validation=True,
                    summary="Priority monitoring required; retain urgency while validating or refreshing orbital elements.",
                ),
            )
        return (
            "priority_monitoring",
            RecommendedAction(
                action_code="priority_monitoring",
                urgency_tier="priority",
                requires_data_verification=False,
                requires_additional_validation=False,
                summary="Priority monitoring recommended ahead of TCA.",
            ),
        )

    if confidence_level == DataConfidenceLevel.INSUFFICIENT:
        return (
            "verify_data_and_reassess",
            RecommendedAction(
                action_code="verify_data_and_reassess",
                urgency_tier="verification_required",
                requires_data_verification=True,
                requires_additional_validation=True,
                summary="Insufficient data confidence; verify orbital inputs and reassess (low nominal severity does not establish safety).",
            ),
        )

    if risk_level == RiskLevel.MODERATE:
        if confidence_level == DataConfidenceLevel.LOW:
            return (
                "routine_tracking",
                RecommendedAction(
                    action_code="routine_tracking_with_validation",
                    urgency_tier="routine",
                    requires_data_verification=False,
                    requires_additional_validation=True,
                    summary="Routine tracking with additional validation due to low data confidence.",
                ),
            )
        return (
            "routine_tracking",
            RecommendedAction(
                action_code="routine_tracking",
                urgency_tier="routine",
                requires_data_verification=False,
                requires_additional_validation=False,
                summary="Routine tracking recommended.",
            ),
        )

    if confidence_level == DataConfidenceLevel.LOW:
        return (
            "standard_catalog_watch",
            RecommendedAction(
                action_code="standard_catalog_watch_with_validation",
                urgency_tier="watch",
                requires_data_verification=False,
                requires_additional_validation=True,
                summary="Standard catalog watch with additional data validation recommended.",
            ),
        )
    return (
        "standard_catalog_watch",
        RecommendedAction(
            action_code="standard_catalog_watch",
            urgency_tier="watch",
            requires_data_verification=False,
            requires_additional_validation=False,
            summary="Standard catalog watch.",
        ),
    )


def assess_conjunction(
    event: ConjunctionEvent,
    screening_completeness: Optional[ScreeningCompleteness] = None,
    reference_time: Optional[datetime] = None,
) -> ConjunctionRiskAssessment:
    sep_km = _validate_finite_non_negative(event.minimum_separation_km, "minimum_separation_km")
    rel_speed_km_s = _validate_finite_non_negative(event.relative_speed_km_s, "relative_speed_km_s")
    if event.achieved_tolerance_seconds is not None:
        _validate_finite_non_negative(event.achieved_tolerance_seconds, "achieved_tolerance_seconds")
    _validate_object_state(event.object_a, "object_a")
    _validate_object_state(event.object_b, "object_b")

    w_sep, w_urg, w_vel = _normalize_separation_dominant_weights()
    sep_scale, urg_half, vel_half, t_mod, t_high, t_crit = _validate_runtime_thresholds()

    tca_utc = normalize_utc_timestamp(event.tca_utc)
    if reference_time is not None:
        ref_utc = normalize_utc_timestamp(reference_time)
        time_until_sec = (tca_utc - ref_utc).total_seconds()
        is_past = time_until_sec < 0.0
    else:
        time_until_sec = _validate_finite(event.time_until_tca_seconds, "time_until_tca_seconds")
        if event.has_passed and time_until_sec > 0.0:
            raise InvalidParametersError(
                "Inconsistent temporal metadata: has_passed=True with positive time_until_tca_seconds."
            )
        if (not event.has_passed) and time_until_sec < 0.0:
            raise InvalidParametersError(
                "Inconsistent temporal metadata: has_passed=False with negative time_until_tca_seconds."
            )
        is_past = event.has_passed or time_until_sec < 0.0
        ref_utc = tca_utc - timedelta(seconds=time_until_sec)

    sep_factor = math.exp(-sep_km / sep_scale)
    sep_score_raw = w_sep * sep_factor

    if is_past:
        urg_score_raw = 0.0
    else:
        t_hours = max(0.0, time_until_sec) / 3600.0
        urg_factor = math.pow(0.5, t_hours / urg_half)
        urg_score_raw = w_urg * sep_factor * urg_factor

    vel_factor = rel_speed_km_s / (rel_speed_km_s + vel_half)
    vel_score_raw = w_vel * sep_factor * vel_factor

    sep_score = round(sep_score_raw, 4)
    urg_score = round(urg_score_raw, 4)
    vel_score = round(vel_score_raw, 4)
    total_score = round(min(100.0, max(0.0, sep_score_raw + urg_score_raw + vel_score_raw)), 4)

    risk_level = _classify_risk_level(total_score, t_mod=t_mod, t_high=t_high, t_crit=t_crit)
    confidence, warnings = _evaluate_data_confidence(event, screening_completeness)
    priority, action = _build_recommended_action(risk_level, confidence.confidence_level, is_past)

    primary_factors: List[str] = [
        f"Minimum predicted separation is {sep_km:.3f} km (separation contribution {sep_score:.2f}/{w_sep:.1f}).",
        f"Proximity-modulated relative speed is {rel_speed_km_s:.3f} km/s (severity contribution {vel_score:.2f}/{w_vel:.1f}).",
    ]
    if is_past:
        primary_factors.append(
            f"TCA occurred {abs(time_until_sec) / 3600.0:.2f} hours before reference time (historical event; urgency contribution 0.00/{w_urg:.1f})."
        )
        warnings.append("Conjunction TCA is in the past; assessment is for historical review only.")
    else:
        primary_factors.append(
            f"Time remaining until TCA is {time_until_sec / 3600.0:.2f} hours (proximity-modulated urgency {urg_score:.2f}/{w_urg:.1f})."
        )

    contributions = RiskComponentContributions(
        separation_score=sep_score,
        urgency_score=urg_score,
        relative_velocity_score=vel_score,
        total_score=total_score,
        separation_weight=round(w_sep, 4),
        urgency_weight=round(w_urg, 4),
        relative_velocity_weight=round(w_vel, 4),
    )

    return ConjunctionRiskAssessment(
        event_id=event.event_id,
        dataset_id=event.dataset_id,
        object_a_norad_id=event.object_a.norad_cat_id,
        object_a_name=event.object_a.object_name,
        object_a_category=event.object_a.category,
        object_b_norad_id=event.object_b.norad_cat_id,
        object_b_name=event.object_b.object_name,
        object_b_category=event.object_b.category,
        tca_utc=tca_utc,
        assessment_reference_time_utc=ref_utc,
        time_until_tca_seconds=round(time_until_sec, 6),
        is_past_conjunction=is_past,
        minimum_separation_km=sep_km,
        relative_speed_km_s=rel_speed_km_s,
        risk_score=total_score,
        risk_classification=risk_level,
        score_contributions=contributions,
        data_confidence=confidence,
        primary_factors=primary_factors,
        recommended_priority=priority,
        recommended_action=action,
        warnings=warnings,
        scientific_limitations=list(_SCIENTIFIC_LIMITATIONS),
        algorithm_version=RISK_ALGORITHM_VERSION,
    )


def assess_conjunctions_batch(
    events: Sequence[ConjunctionEvent],
    summary: Optional[ScreeningSummary] = None,
    reference_time: Optional[datetime] = None,
    sort_by_risk: bool = True,
) -> BatchRiskAssessmentResponse:
    t0 = time.perf_counter()
    completeness = summary.completeness if summary is not None else None
    ref_time = reference_time
    if ref_time is None and summary is not None:
        ref_time = summary.evaluation_reference_time_utc

    seen_ids = set()
    for ev in events:
        if ev.event_id in seen_ids:
            raise InvalidParametersError(f"Duplicate conjunction event_id '{ev.event_id}' in batch.")
        seen_ids.add(ev.event_id)
        if summary is not None and ev.dataset_id != summary.dataset_id:
            raise InvalidParametersError(
                f"Event '{ev.event_id}' dataset_id '{ev.dataset_id}' does not match summary dataset_id '{summary.dataset_id}'."
            )

    assessments: List[ConjunctionRiskAssessment] = [
        assess_conjunction(ev, screening_completeness=completeness, reference_time=ref_time)
        for ev in events
    ]

    if sort_by_risk:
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

    counts_risk: Dict[str, int] = {lvl.value: 0 for lvl in RiskLevel}
    counts_conf: Dict[str, int] = {lvl.value: 0 for lvl in DataConfidenceLevel}
    upcoming_count = 0
    past_count = 0
    highest_upcoming_id: Optional[str] = None
    highest_upcoming_score: Optional[float] = None
    highest_id: Optional[str] = None
    highest_score: Optional[float] = None

    for a in assessments:
        counts_risk[a.risk_classification.value] += 1
        counts_conf[a.data_confidence.confidence_level.value] += 1
        if a.is_past_conjunction:
            past_count += 1
        else:
            upcoming_count += 1
            if highest_upcoming_score is None or a.risk_score > highest_upcoming_score:
                highest_upcoming_score = a.risk_score
                highest_upcoming_id = a.event_id
        if highest_score is None or a.risk_score > highest_score:
            highest_score = a.risk_score
            highest_id = a.event_id

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    batch_summary = BatchRiskAssessmentSummary(
        total_assessed=len(assessments),
        counts_by_risk_level=counts_risk,
        counts_by_confidence_level=counts_conf,
        upcoming_conjunctions_count=upcoming_count,
        past_conjunctions_count=past_count,
        highest_upcoming_risk_event_id=highest_upcoming_id,
        highest_upcoming_risk_score=highest_upcoming_score,
        highest_risk_event_id=highest_id,
        highest_risk_score=highest_score,
        screening_completeness=completeness,
        computation_time_ms=round(elapsed_ms, 3),
        algorithm_version=RISK_ALGORITHM_VERSION,
    )
    return BatchRiskAssessmentResponse(summary=batch_summary, assessments=assessments)
