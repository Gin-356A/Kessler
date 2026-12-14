import hashlib
import math
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app import config
from app.services import compute_engine
from app.models.collision import ConjunctionEvent, ConjunctionObjectState, ScreeningCompleteness
from app.models.maneuver import (
    DynamicsModelType,
    IntegrationStatus,
    ManeuverCapabilityStatus,
    ManeuverDeltaVInput,
    SimulationSuitabilityStatus,
)
from app.models.optimization import (
    CandidateResult,
    CandidateStatus,
    ClosestApproachResult,
    ClosestApproachStatus,
    FinalistReconstructionRecord,
    OptimizationRequest,
    OptimizationResult,
    OptimizationStatus,
)
from app.models.orbit import CartesianPosition, CartesianVelocity
from app.models.risk import ConjunctionRiskAssessment, RiskLevel
from app.models.satellite import SatelliteRecord
from app.models.secondary_screening import (
    CatalogCoverageSummary,
    EncounterAssociationStatus,
    FinalAssessmentStatus,
    FinalManeuverAssessmentRequest,
    FinalManeuverAssessmentResponse,
    SearchEvidence,
    PublicFinalistSummary,
    PublicManeuverOptimizeResponse,
    PublicResultEnvelope,
    SecondaryEncounterComparison,
    SecondaryScreeningProfile,
    SecondaryScreeningRequest,
    SecondaryScreeningResult,
)
from app.services import (
    collision_service,
    maneuver_service,
    optimization_service,
    orbit_service,
    risk_service,
)
from app.services.closest_approach import find_all_closest_approaches
from app.services.maneuver_dynamics import (
    compute_solution_diagnostics,
    integrate_orbit_dop853,
    resolve_delta_v,
    validate_orbital_state,
)
from app.services.orbit_service import (
    InvalidParametersError,
    SatelliteNotFoundError,
    normalize_utc_timestamp,
)

SECONDARY_SCREENING_ALGORITHM_VERSION = "1.1.0"
FINAL_ASSESSMENT_ALGORITHM_VERSION = "1.1.0"

_SECONDARY_LIMITATIONS: Tuple[str, ...] = (
    "Secondary screening uses heuristic acceleration-bounded broad-phase filtering between DOP853 (primary) and SGP4 (catalog); global minimization is not certified.",
    "Hypothetical maneuvered encounters use deterministic separation/risk metrics without calibrated collision probability (Pc) or covariance.",
    "Absence of detected secondary encounters does not guarantee physical flight safety or verified spacecraft maneuver authority.",
    "All maneuver candidates retain unverified_hypothetical capability status.",
)

_RISK_ORDER: Dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MODERATE: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}

_sec_lock = threading.RLock()
_sec_cache_gen: int = 0
_sec_cache: "OrderedDict[Tuple[Any, ...], Tuple[float, SecondaryScreeningResult, int]]" = OrderedDict()
_catalog_coarse_cache: "OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, np.ndarray, int]]" = OrderedDict()
_public_results: "OrderedDict[str, PublicResultEnvelope]" = OrderedDict()
_released_public_results: "OrderedDict[str, bool]" = OrderedDict()
_expired_public_results: "OrderedDict[str, bool]" = OrderedDict()
_shutdown_flag = threading.Event()

_adm_lock = threading.Lock()
_adm_cv = threading.Condition(_adm_lock)
_active_screenings: int = 0
_queued_screenings: int = 0
_active_temp_bytes: int = 0


def ensure_secondary_screening_ready() -> None:
    _shutdown_flag.clear()


def shutdown_secondary_screening() -> None:
    _shutdown_flag.set()
    release_all_public_results()
    clear_secondary_screening_cache()


def clear_secondary_screening_cache() -> None:
    global _sec_cache_gen
    with _sec_lock:
        _sec_cache_gen += 1
        _sec_cache.clear()
        _catalog_coarse_cache.clear()


def get_secondary_resource_stats() -> Dict[str, int]:
    with _sec_lock:
        cache_bytes = sum(v[2] for v in _sec_cache.values())
        coarse_bytes = sum(v[3] for v in _catalog_coarse_cache.values())
        pub_bytes = sum(v.estimated_bytes for v in _public_results.values())
    with _adm_lock:
        temp_b = _active_temp_bytes
        act_s = _active_screenings
        q_s = _queued_screenings
    return {
        "sec_cache_entries": len(_sec_cache),
        "sec_cache_bytes": cache_bytes,
        "coarse_cache_entries": len(_catalog_coarse_cache),
        "coarse_cache_bytes": coarse_bytes,
        "public_results_entries": len(_public_results),
        "public_results_bytes": pub_bytes,
        "active_temp_bytes": temp_b,
        "active_screenings": act_s,
        "queued_screenings": q_s,
        "total_secondary_bytes": cache_bytes + coarse_bytes + pub_bytes + temp_b,
    }


def _acquire_screening_permit(temp_bytes: int) -> None:
    global _active_screenings, _queued_screenings, _active_temp_bytes
    max_active = config.SECONDARY_MAX_CONCURRENT_SCREENINGS
    max_queued = config.SECONDARY_MAX_QUEUED_SCREENINGS
    timeout = config.SECONDARY_QUEUE_TIMEOUT_SECONDS
    max_mem = int(config.SECONDARY_MAX_MEMORY_MB * 1024 * 1024)
    deadline = time.monotonic() + timeout

    with _sec_lock:
        expired = _purge_expired_public_results_locked(datetime.now(timezone.utc))
        retained_bytes = (
            sum(v[2] for v in _sec_cache.values())
            + sum(v[3] for v in _catalog_coarse_cache.values())
            + sum(v.estimated_bytes for v in _public_results.values())
        )
        while retained_bytes + _active_temp_bytes + temp_bytes > max_mem and (_catalog_coarse_cache or _sec_cache):
            if _catalog_coarse_cache:
                _, evicted = _catalog_coarse_cache.popitem(last=False)
                retained_bytes -= evicted[3]
            elif _sec_cache:
                _, evicted_s = _sec_cache.popitem(last=False)
                retained_bytes -= evicted_s[2]

    _release_dependent_reconstructions(expired)
    with _adm_cv:
        if _shutdown_flag.is_set():
            raise maneuver_service.ManeuverOverloadError("Secondary screening service is shutting down.")
        if _active_screenings < max_active:
            if _active_temp_bytes + temp_bytes > max_mem:
                raise maneuver_service.ManeuverOverloadError("Secondary screening memory budget exceeded.")
            _active_screenings += 1
            _active_temp_bytes += temp_bytes
            return
        if _queued_screenings >= max_queued:
            raise maneuver_service.ManeuverOverloadError("Secondary screening admission queue is full.")
        _queued_screenings += 1
        try:
            while _active_screenings >= max_active:
                if _shutdown_flag.is_set():
                    raise maneuver_service.ManeuverOverloadError("Secondary screening service is shutting down.")
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise maneuver_service.ManeuverOverloadError("Timed out waiting for secondary screening permit.")
                _adm_cv.wait(timeout=rem)
            if _active_temp_bytes + temp_bytes > max_mem:
                raise maneuver_service.ManeuverOverloadError("Secondary screening memory budget exceeded.")
            _active_screenings += 1
            _active_temp_bytes += temp_bytes
        finally:
            _queued_screenings -= 1


def _release_screening_permit(temp_bytes: int) -> None:
    global _active_screenings, _active_temp_bytes
    with _adm_cv:
        _active_screenings = max(0, _active_screenings - 1)
        _active_temp_bytes = max(0, _active_temp_bytes - temp_bytes)
        _adm_cv.notify()


def _release_dependent_reconstructions(rec_ids: Sequence[str]) -> None:
    if not rec_ids:
        return
    with _sec_lock:
        still_referenced = {
            rid for env in _public_results.values() for rid in env.dependent_reconstruction_ids
        }
    for rid in rec_ids:
        if rid not in still_referenced:
            try:
                rec = optimization_service.get_finalist_reconstruction(rid)
                optimization_service.release_finalist_reconstruction(rec)
            except Exception:
                pass


def _purge_expired_public_results_locked(now_utc: datetime) -> List[str]:
    orphan_recs: List[str] = []
    for rid, env in list(_public_results.items()):
        if now_utc > normalize_utc_timestamp(env.expires_at_utc):
            _public_results.pop(rid, None)
            _expired_public_results[rid] = True
            while len(_expired_public_results) > 4096:
                _expired_public_results.popitem(last=False)
            orphan_recs.extend(env.dependent_reconstruction_ids)
    return orphan_recs


def register_public_result(envelope: PublicResultEnvelope) -> None:
    now_utc = datetime.now(timezone.utc)
    if now_utc > normalize_utc_timestamp(envelope.expires_at_utc):
        raise InvalidParametersError("Cannot register an already-expired public result.")
    est_b = max(512, len(envelope.model_dump_json()))
    env_sized = envelope.model_copy(update={"estimated_bytes": est_b})
    to_release_recs: List[str] = []
    with _sec_lock:
        to_release_recs.extend(_purge_expired_public_results_locked(now_utc))
        _public_results[env_sized.result_id] = env_sized
        _public_results.move_to_end(env_sized.result_id)
        while len(_public_results) > config.SECONDARY_RESULT_CACHE_MAX_SIZE * 2:
            old_id, old_env = _public_results.popitem(last=False)
            _released_public_results[old_id] = True
            to_release_recs.extend(old_env.dependent_reconstruction_ids)
            while len(_released_public_results) > 4096:
                _released_public_results.popitem(last=False)
    _release_dependent_reconstructions(to_release_recs)


def get_public_result(result_id: str) -> PublicResultEnvelope:
    now_utc = datetime.now(timezone.utc)
    orphan_recs: List[str] = []
    with _sec_lock:
        orphan_recs.extend(_purge_expired_public_results_locked(now_utc))
        if result_id in _expired_public_results and result_id not in _public_results:
            if orphan_recs:
                _release_dependent_reconstructions(orphan_recs)
            raise InvalidParametersError(f"Result reference '{result_id}' has expired.")
        if result_id in _released_public_results and result_id not in _public_results:
            if orphan_recs:
                _release_dependent_reconstructions(orphan_recs)
            raise InvalidParametersError(f"Result reference '{result_id}' has been released or evicted.")
        env = _public_results.get(result_id)
        if env is None:
            if orphan_recs:
                _release_dependent_reconstructions(orphan_recs)
            raise SatelliteNotFoundError(f"Result reference '{result_id}' was not found.")
        if now_utc > normalize_utc_timestamp(env.expires_at_utc):
            _public_results.pop(result_id, None)
            _expired_public_results[result_id] = True
            orphan_recs.extend(env.dependent_reconstruction_ids)
            _release_dependent_reconstructions(orphan_recs)
            raise InvalidParametersError(f"Result reference '{result_id}' has expired.")
    if orphan_recs:
        _release_dependent_reconstructions(orphan_recs)
    return env


def release_public_result(result_id: str) -> bool:
    removed_env: Optional[PublicResultEnvelope] = None
    with _sec_lock:
        removed_env = _public_results.pop(result_id, None)
        if removed_env is None:
            return False
        _released_public_results[result_id] = True
        while len(_released_public_results) > 4096:
            _released_public_results.popitem(last=False)
    _release_dependent_reconstructions(removed_env.dependent_reconstruction_ids)
    return True


def release_all_public_results() -> None:
    all_deps: List[str] = []
    with _sec_lock:
        for rid, env in list(_public_results.items()):
            _released_public_results[rid] = True
            all_deps.extend(env.dependent_reconstruction_ids)
        _public_results.clear()
        while len(_released_public_results) > 4096:
            _released_public_results.popitem(last=False)
    _release_dependent_reconstructions(all_deps)


def _compute_effective_risk_threshold_km(max_acceptable_risk_level: RiskLevel) -> float:
    if max_acceptable_risk_level == RiskLevel.CRITICAL:
        return 0.0
    if max_acceptable_risk_level == RiskLevel.HIGH:
        thr_score = config.RISK_THRESHOLD_CRITICAL
    elif max_acceptable_risk_level == RiskLevel.MODERATE:
        thr_score = config.RISK_THRESHOLD_HIGH
    else:
        thr_score = config.RISK_THRESHOLD_MODERATE
    sep_risk = -config.RISK_SEPARATION_SCALE_KM * math.log(max(1e-6, thr_score / 100.0))
    return sep_risk + 0.1


def _parse_epoch_dt(epoch_str: Optional[str]) -> Optional[datetime]:
    if not epoch_str:
        return None
    cleaned = epoch_str[:-1] + "+00:00" if epoch_str.endswith("Z") else epoch_str
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _score_hypothetical_encounter(
    event_id: str,
    dataset_id: str,
    tca_utc: datetime,
    sep_km: float,
    rel_speed_km_s: float,
    p1: np.ndarray,
    v1: np.ndarray,
    p2: np.ndarray,
    v2: np.ndarray,
    target_rec: SatelliteRecord,
    sec_rec: SatelliteRecord,
    eval_ref_utc: datetime,
    completeness: ScreeningCompleteness,
) -> ConjunctionRiskAssessment:
    dr = p2 - p1
    dv = v2 - v1
    t_ep_a = _parse_epoch_dt(target_rec.epoch)
    t_ep_b = _parse_epoch_dt(sec_rec.epoch)
    ev = ConjunctionEvent(
        event_id=event_id,
        dataset_id=dataset_id,
        tca_utc=normalize_utc_timestamp(tca_utc),
        minimum_separation_km=max(0.0, float(sep_km)),
        relative_speed_km_s=max(0.0, float(rel_speed_km_s)),
        relative_position_gcrs_km=CartesianPosition(x_km=float(dr[0]), y_km=float(dr[1]), z_km=float(dr[2])),
        relative_velocity_gcrs_km_s=CartesianVelocity(
            vx_km_s=float(dv[0]),
            vy_km_s=float(dv[1]),
            vz_km_s=float(dv[2]),
            speed_km_s=max(0.0, float(np.linalg.norm(dv))),
        ),
        time_until_tca_seconds=(normalize_utc_timestamp(tca_utc) - normalize_utc_timestamp(eval_ref_utc)).total_seconds(),
        has_passed=normalize_utc_timestamp(tca_utc) < normalize_utc_timestamp(eval_ref_utc),
        refinement_status="converged",
        achieved_tolerance_seconds=config.OPTIMIZATION_CA_TIME_TOLERANCE_SECONDS,
        object_a=ConjunctionObjectState(
            object_name=target_rec.object_name,
            norad_cat_id=target_rec.norad_cat_id,
            category=target_rec.category,
            orbital_epoch_utc=orbit_service.format_orbital_epoch_utc(target_rec.epoch),
            orbital_element_age_at_tca_seconds=(
                (normalize_utc_timestamp(tca_utc) - t_ep_a).total_seconds()
                if t_ep_a is not None
                else None
            ),
            retrieved_at_utc=target_rec.retrieved_at,
            position_gcrs_km=CartesianPosition(x_km=float(p1[0]), y_km=float(p1[1]), z_km=float(p1[2])),
            velocity_gcrs_km_s=CartesianVelocity(
                vx_km_s=float(v1[0]), vy_km_s=float(v1[1]), vz_km_s=float(v1[2]), speed_km_s=float(np.linalg.norm(v1))
            ),
            freshness=target_rec.freshness,
            data_source_status="demonstration" if target_rec.source_provider else "persisted",
        ),
        object_b=ConjunctionObjectState(
            object_name=sec_rec.object_name,
            norad_cat_id=sec_rec.norad_cat_id,
            category=sec_rec.category,
            orbital_epoch_utc=orbit_service.format_orbital_epoch_utc(sec_rec.epoch),
            orbital_element_age_at_tca_seconds=(
                (normalize_utc_timestamp(tca_utc) - t_ep_b).total_seconds()
                if t_ep_b is not None
                else None
            ),
            retrieved_at_utc=sec_rec.retrieved_at,
            position_gcrs_km=CartesianPosition(x_km=float(p2[0]), y_km=float(p2[1]), z_km=float(p2[2])),
            velocity_gcrs_km_s=CartesianVelocity(
                vx_km_s=float(v2[0]), vy_km_s=float(v2[1]), vz_km_s=float(v2[2]), speed_km_s=float(np.linalg.norm(v2))
            ),
            freshness=sec_rec.freshness,
            data_source_status="demonstration" if sec_rec.source_provider else "persisted",
        ),
        warnings=("Hypothetical maneuvered encounter assessment; not calibrated collision probability.",),
    )
    return risk_service.assess_conjunction(ev, screening_completeness=completeness, reference_time=eval_ref_utc)


def _merge_interval_indices(indices: np.ndarray, coarse_times: Sequence[datetime], pad_steps: int = 1) -> List[Tuple[datetime, datetime]]:
    if indices.size == 0:
        return []
    n_t = len(coarse_times)
    windows: List[Tuple[int, int]] = []
    cur_lo = max(0, int(indices[0]) - pad_steps)
    cur_hi = min(n_t - 1, int(indices[0]) + 1 + pad_steps)
    for k in indices[1:]:
        lo = max(0, int(k) - pad_steps)
        hi = min(n_t - 1, int(k) + 1 + pad_steps)
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            windows.append((cur_lo, cur_hi))
            cur_lo, cur_hi = lo, hi
    windows.append((cur_lo, cur_hi))
    return [(coarse_times[a], coarse_times[b]) for a, b in windows if b > a]


def _refine_object_encounters(
    primary_eval: Callable[[Sequence[datetime]], Tuple[np.ndarray, np.ndarray]],
    sec_rec: SatelliteRecord,
    windows: Sequence[Tuple[datetime, datetime]],
    threshold_km: float,
    burn_time_utc: datetime,
    orig_tca_utc: datetime,
    ca_eval_counter: List[int],
    prop_eval_counter: List[int],
) -> Tuple[List[ClosestApproachResult], int, int]:
    def _sec_eval(ts: Sequence[datetime]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = orbit_service.propagate_batch([sec_rec], ts)
        prop_eval_counter[0] += len(ts)
        return b.positions_km[0], b.velocities_km_s[0], b.validity_mask[0]

    encounters: List[ClosestApproachResult] = []
    unresolved_cnt = 0
    invalid_cnt = 0
    dedup_tol_sec = max(config.OPTIMIZATION_CA_TIME_TOLERANCE_SECONDS * 4.0, 0.25)

    for w_start, w_end in windows:
        span = (w_end - w_start).total_seconds()
        n_scan = min(200, max(15, int(math.ceil(span / 4.0)) + 1))
        found_list, n_unres, n_inv, n_evals = find_all_closest_approaches(
            primary_eval=primary_eval,
            secondary_eval_with_mask=_sec_eval,
            window_start_utc=w_start,
            window_end_utc=w_end,
            threshold_km=threshold_km,
            initial_scan_points=n_scan,
            max_refinement_iterations=config.OPTIMIZATION_CA_MAX_REFINEMENT_ITERS,
            time_tolerance_seconds=config.OPTIMIZATION_CA_TIME_TOLERANCE_SECONDS,
            max_function_evaluations=config.OPTIMIZATION_CA_MAX_FUNCTION_EVALS,
            required_boundary_times_utc=[burn_time_utc, orig_tca_utc],
            heuristic_accel_bound_km_s2=config.SECONDARY_HEURISTIC_ACCEL_BOUND_KM_S2,
        )
        ca_eval_counter[0] += n_evals
        unresolved_cnt += n_unres
        invalid_cnt += n_inv
        for ca in found_list:
            if not any(
                e.tca_utc is not None
                and ca.tca_utc is not None
                and abs((e.tca_utc - ca.tca_utc).total_seconds()) <= dedup_tol_sec
                for e in encounters
            ):
                encounters.append(ca)
    return encounters, unresolved_cnt, invalid_cnt


def _associate_encounters(
    nom_list: Sequence[ClosestApproachResult],
    man_list: Sequence[ClosestApproachResult],
    sec_rec: SatelliteRecord,
    target_rec: SatelliteRecord,
    dataset_id: str,
    eval_ref_utc: datetime,
    is_orig_sec: bool,
    reporting_threshold_km: float,
    min_sec_sep_km: float,
    max_risk: RiskLevel,
    obj_complete: bool,
) -> List[SecondaryEncounterComparison]:
    max_match_sec = 600.0
    sep_tol_km = 1e-3
    comparisons: List[SecondaryEncounterComparison] = []
    used_nom: set[int] = set()
    used_man: set[int] = set()

    pairs_score: List[Tuple[float, int, int]] = []
    for ni, nc in enumerate(nom_list):
        for mi, mc in enumerate(man_list):
            if nc.tca_utc is not None and mc.tca_utc is not None:
                dt = abs((nc.tca_utc - mc.tca_utc).total_seconds())
                if dt <= max_match_sec:
                    pairs_score.append((dt, ni, mi))
    pairs_score.sort(key=lambda x: x[0])

    ambig_nom: set[int] = set()
    ambig_man: set[int] = set()
    for ni, nc in enumerate(nom_list):
        if nc.tca_utc is None:
            continue
        close_m = [
            mi
            for mi, mc in enumerate(man_list)
            if mc.tca_utc is not None and abs((nc.tca_utc - mc.tca_utc).total_seconds()) <= max_match_sec
        ]
        if len(close_m) > 1:
            ambig_nom.add(ni)
            ambig_man.update(close_m)
    for mi, mc in enumerate(man_list):
        if mc.tca_utc is None:
            continue
        close_n = [
            ni
            for ni, nc in enumerate(nom_list)
            if nc.tca_utc is not None and abs((mc.tca_utc - nc.tca_utc).total_seconds()) <= max_match_sec
        ]
        if len(close_n) > 1:
            ambig_man.add(mi)
            ambig_nom.update(close_n)

    comp_completeness = ScreeningCompleteness.COMPLETE if obj_complete else ScreeningCompleteness.PARTIAL

    def _build_risk(ca: Optional[ClosestApproachResult], tag: str) -> Optional[ConjunctionRiskAssessment]:
        if (
            ca is None
            or ca.tca_utc is None
            or ca.minimum_separation_km is None
            or ca.relative_speed_km_s is None
            or ca.primary_position_gcrs_km is None
            or ca.primary_velocity_gcrs_km_s is None
            or ca.secondary_position_gcrs_km is None
            or ca.secondary_velocity_gcrs_km_s is None
        ):
            return None
        p1 = np.array([ca.primary_position_gcrs_km.x_km, ca.primary_position_gcrs_km.y_km, ca.primary_position_gcrs_km.z_km])
        v1 = np.array([ca.primary_velocity_gcrs_km_s.vx_km_s, ca.primary_velocity_gcrs_km_s.vy_km_s, ca.primary_velocity_gcrs_km_s.vz_km_s])
        p2 = np.array([ca.secondary_position_gcrs_km.x_km, ca.secondary_position_gcrs_km.y_km, ca.secondary_position_gcrs_km.z_km])
        v2 = np.array([ca.secondary_velocity_gcrs_km_s.vx_km_s, ca.secondary_velocity_gcrs_km_s.vy_km_s, ca.secondary_velocity_gcrs_km_s.vz_km_s])
        return _score_hypothetical_encounter(
            f"hyp-{tag}-{sec_rec.norad_cat_id}",
            dataset_id,
            ca.tca_utc,
            ca.minimum_separation_km,
            ca.relative_speed_km_s,
            p1,
            v1,
            p2,
            v2,
            target_rec,
            sec_rec,
            eval_ref_utc,
            comp_completeness,
        )

    def _check_violates(m_sep: Optional[float], m_risk: Optional[ConjunctionRiskAssessment]) -> bool:
        if is_orig_sec:
            return False
        if m_sep is not None and m_sep < min_sec_sep_km:
            return True
        if m_risk is not None and _RISK_ORDER[m_risk.risk_classification] > _RISK_ORDER[max_risk]:
            return True
        return False

    for _, ni, mi in pairs_score:
        if ni in used_nom or mi in used_man:
            continue
        used_nom.add(ni)
        used_man.add(mi)
        nc = nom_list[ni]
        mc = man_list[mi]
        n_sep = nc.minimum_separation_km
        m_sep = mc.minimum_separation_km
        sep_chg = (m_sep - n_sep) if (m_sep is not None and n_sep is not None) else None
        if ni in ambig_nom or mi in ambig_man:
            assoc = EncounterAssociationStatus.AMBIGUOUS_ASSOCIATION
        elif not obj_complete or mc.status == ClosestApproachStatus.UNRESOLVED:
            assoc = EncounterAssociationStatus.UNRESOLVED_ENCOUNTER
        elif sep_chg is not None and sep_chg > sep_tol_km:
            assoc = EncounterAssociationStatus.IMPROVED_EXISTING
        elif sep_chg is not None and sep_chg < -sep_tol_km:
            assoc = EncounterAssociationStatus.WORSENED_EXISTING
        else:
            assoc = EncounterAssociationStatus.UNCHANGED_EXISTING

        m_risk = _build_risk(mc, "man")
        n_risk = _build_risk(nc, "nom")
        violates = _check_violates(m_sep, m_risk) or (assoc == EncounterAssociationStatus.AMBIGUOUS_ASSOCIATION and not is_orig_sec)

        assoc_id = hashlib.sha256(f"{sec_rec.norad_cat_id}|{ni}|{mi}".encode("utf-8")).hexdigest()[:12]
        comparisons.append(
            SecondaryEncounterComparison(
                association_id=assoc_id,
                secondary_norad_id=sec_rec.norad_cat_id,
                secondary_name=sec_rec.object_name,
                secondary_category=sec_rec.category,
                is_original_conjunction_object=is_orig_sec,
                nominal_tca_utc=nc.tca_utc,
                nominal_separation_km=n_sep,
                nominal_relative_speed_km_s=nc.relative_speed_km_s,
                maneuvered_tca_utc=mc.tca_utc,
                maneuvered_separation_km=m_sep,
                maneuvered_relative_speed_km_s=mc.relative_speed_km_s,
                separation_change_km=sep_chg,
                association_status=assoc,
                crosses_reporting_threshold=(m_sep is not None and m_sep <= reporting_threshold_km),
                violates_secondary_constraint=violates,
                search_completeness=comp_completeness,
                maneuvered_risk_assessment=m_risk,
                nominal_risk_assessment=n_risk,
            )
        )

    for mi, mc in enumerate(man_list):
        if mi in used_man:
            continue
        m_sep = mc.minimum_separation_km
        m_risk = _build_risk(mc, f"new-{mi}")
        violates = _check_violates(m_sep, m_risk)
        assoc_id = hashlib.sha256(f"{sec_rec.norad_cat_id}|new|{mi}".encode("utf-8")).hexdigest()[:12]
        comparisons.append(
            SecondaryEncounterComparison(
                association_id=assoc_id,
                secondary_norad_id=sec_rec.norad_cat_id,
                secondary_name=sec_rec.object_name,
                secondary_category=sec_rec.category,
                is_original_conjunction_object=is_orig_sec,
                maneuvered_tca_utc=mc.tca_utc,
                maneuvered_separation_km=m_sep,
                maneuvered_relative_speed_km_s=mc.relative_speed_km_s,
                association_status=(
                    EncounterAssociationStatus.NEWLY_INTRODUCED
                    if obj_complete
                    else EncounterAssociationStatus.UNRESOLVED_ENCOUNTER
                ),
                crosses_reporting_threshold=(m_sep is not None and m_sep <= reporting_threshold_km),
                violates_secondary_constraint=violates,
                search_completeness=comp_completeness,
                maneuvered_risk_assessment=m_risk,
            )
        )

    for ni, nc in enumerate(nom_list):
        if ni in used_nom:
            continue
        n_risk = _build_risk(nc, f"old-{ni}")
        assoc_id = hashlib.sha256(f"{sec_rec.norad_cat_id}|old|{ni}".encode("utf-8")).hexdigest()[:12]
        comparisons.append(
            SecondaryEncounterComparison(
                association_id=assoc_id,
                secondary_norad_id=sec_rec.norad_cat_id,
                secondary_name=sec_rec.object_name,
                secondary_category=sec_rec.category,
                is_original_conjunction_object=is_orig_sec,
                nominal_tca_utc=nc.tca_utc,
                nominal_separation_km=nc.minimum_separation_km,
                nominal_relative_speed_km_s=nc.relative_speed_km_s,
                association_status=(
                    EncounterAssociationStatus.NO_LONGER_CROSSING_THRESHOLD
                    if obj_complete
                    else EncounterAssociationStatus.UNRESOLVED_ENCOUNTER
                ),
                crosses_reporting_threshold=False,
                violates_secondary_constraint=False,
                search_completeness=comp_completeness,
                nominal_risk_assessment=n_risk,
            )
        )

    return comparisons


def _is_final_acceptable(
    record: FinalistReconstructionRecord,
    recon_consistent: bool,
    horizon_incomplete: bool,
    completeness: ScreeningCompleteness,
    total_invalid_ints: int,
    total_unresolved_ints: int,
    orig_comparison: Optional[SecondaryEncounterComparison],
    effective_target_km: float,
    conflicts: int,
) -> bool:
    return (
        record.suitability_status == SimulationSuitabilityStatus.SUITABLE_FOR_FURTHER_ASSESSMENT
        and record.candidate_status == CandidateStatus.SUITABLE_TARGET_MET
        and recon_consistent
        and not horizon_incomplete
        and completeness == ScreeningCompleteness.COMPLETE
        and total_invalid_ints == 0
        and total_unresolved_ints == 0
        and orig_comparison is not None
        and orig_comparison.maneuvered_separation_km is not None
        and orig_comparison.maneuvered_separation_km >= effective_target_km
        and orig_comparison.search_completeness == ScreeningCompleteness.COMPLETE
        and conflicts == 0
    )


@compute_engine.coordinated("screen_finalist_secondary_conjunctions", maneuver_service.ManeuverOverloadError)
def screen_finalist_secondary_conjunctions(
    request: SecondaryScreeningRequest,
) -> SecondaryScreeningResult:
    if _shutdown_flag.is_set():
        raise maneuver_service.ManeuverOverloadError("Secondary screening service is shutting down.")

    t_wall0 = time.monotonic()
    risk_det_km = _compute_effective_risk_threshold_km(request.max_acceptable_risk_level)
    eff_detect_thresh_km = max(
        request.secondary_threshold_km,
        request.min_secondary_separation_km,
        risk_det_km,
    )
    if eff_detect_thresh_km > config.COLLISION_MAX_THRESHOLD_KM:
        raise InvalidParametersError(
            f"Effective detection threshold ({eff_detect_thresh_km:.2f} km) exceeds COLLISION_MAX_THRESHOLD_KM ({config.COLLISION_MAX_THRESHOLD_KM} km)."
        )

    record = optimization_service.get_finalist_reconstruction(request.finalist_ref_id, pin=True)
    permit_acquired = False
    est_temp_bytes = 256 * 1024
    try:
        snap = collision_service.get_catalog_snapshot(record.dataset_id, record.dataset_metadata_digest)
        if snap is None:
            return _make_unavailable_screening_result(
                request,
                record,
                FinalAssessmentStatus.RECONSTRUCTION_UNAVAILABLE,
                ("BOUND_CATALOG_SNAPSHOT_UNAVAILABLE",),
                "Bound catalog snapshot could not be recovered.",
                t_wall0,
                eff_detect_thresh_km,
            )

        bound_target = record.bound_target_separation_km
        eff_target = (
            max(bound_target, request.target_original_separation_km)
            if request.target_original_separation_km is not None
            else bound_target
        )

        comp_payload = (
            SECONDARY_SCREENING_ALGORITHM_VERSION,
            FINAL_ASSESSMENT_ALGORITHM_VERSION,
            record.reconstruction_id,
            record.candidate_id,
            record.dataset_id,
            record.dataset_metadata_digest,
            record.target_record_snapshot.model_dump(mode="json"),
            record.secondary_record_snapshot.model_dump(mode="json"),
            record.canonical_observation_start_utc.isoformat(),
            record.canonical_observation_end_utc.isoformat(),
            record.burn_time_utc.isoformat(),
            record.delta_v.model_dump(mode="json"),
            record.dynamics.model_dump(mode="json"),
            record.solver_settings.model_dump(mode="json"),
            record.reliability_config.model_dump(mode="json"),
            bound_target,
            eff_target,
            request.screening_horizon_hours,
            request.secondary_threshold_km,
            eff_detect_thresh_km,
            request.min_secondary_separation_km,
            request.max_acceptable_risk_level.value,
            request.profile.value,
            request.max_wall_clock_seconds,
            request.diagnostic_mode,
        )
        comp_id = hashlib.sha256(repr(comp_payload).encode("utf-8")).hexdigest()[:16]

        cache_key = (comp_id,)
        with _sec_lock:
            start_gen = _sec_cache_gen
            cached = _sec_cache.get(cache_key)
            if cached is not None:
                cached_at, cached_res, _ = cached
                if (time.monotonic() - cached_at) <= config.SECONDARY_RESULT_TTL_SECONDS:
                    _sec_cache.move_to_end(cache_key)
                    return cached_res.model_copy(
                        update={
                            "screening_id": uuid.uuid4().hex[:16],
                            "coverage": cached_res.coverage.model_copy(update={"served_from_cache": True}),
                        }
                    )
                _sec_cache.pop(cache_key, None)

        if not request.diagnostic_mode:
            if record.candidate_status in {CandidateStatus.INVALID, CandidateStatus.UNSUITABLE}:
                return _make_unavailable_screening_result(
                    request,
                    record,
                    FinalAssessmentStatus.UNSUITABLE_CANDIDATE,
                    ("CANDIDATE_UNSUITABLE_PHASE4C",),
                    "Unsuitable candidate rejected by secondary screening.",
                    t_wall0,
                    eff_detect_thresh_km,
                )
            if (
                record.suitability_status != SimulationSuitabilityStatus.SUITABLE_FOR_FURTHER_ASSESSMENT
                or record.candidate_status in {CandidateStatus.REQUIRES_ADDITIONAL_VALIDATION, CandidateStatus.INCOMPLETE}
            ):
                return _make_unavailable_screening_result(
                    request,
                    record,
                    FinalAssessmentStatus.REQUIRES_ADDITIONAL_VALIDATION,
                    ("CANDIDATE_REQUIRES_ADDITIONAL_VALIDATION",),
                    "Validation-required candidate cannot enter unconditional secondary screening.",
                    t_wall0,
                    eff_detect_thresh_km,
                )

        chunk_objs = min(config.ORBIT_BATCH_OBJECT_CHUNK_SIZE, 100)
        est_n_t = max(10, int(request.screening_horizon_hours * 60) + 2)
        est_temp_bytes = max(256 * 1024, chunk_objs * est_n_t * 64)
        _acquire_screening_permit(est_temp_bytes)
        permit_acquired = True

        t_recon0 = time.monotonic()
        c_s0 = record.canonical_initial_state
        c_r0 = np.array([c_s0.position_gcrs_km.x_km, c_s0.position_gcrs_km.y_km, c_s0.position_gcrs_km.z_km], dtype=np.float64)
        c_v0 = np.array(
            [c_s0.velocity_gcrs_km_s.vx_km_s, c_s0.velocity_gcrs_km_s.vy_km_s, c_s0.velocity_gcrs_km_s.vz_km_s],
            dtype=np.float64,
        )
        c_k = np.array(record.canonical_dynamics.earth_symmetry_axis_gcrs, dtype=np.float64)

        obs_start = normalize_utc_timestamp(record.canonical_observation_start_utc)
        req_end = obs_start + timedelta(hours=request.screening_horizon_hours)
        avail_end = normalize_utc_timestamp(record.canonical_observation_end_utc)
        horizon_incomplete = req_end > avail_end + timedelta(seconds=1.0)
        obs_end = min(req_end, avail_end)
        canon_dur = (obs_end - obs_start).total_seconds()
        if canon_dur <= 0.0:
            return _make_unavailable_screening_result(
                request,
                record,
                FinalAssessmentStatus.INCOMPLETE_SECONDARY_SCREENING,
                ("INVALID_OBSERVATION_WINDOW",),
                "Observation window has non-positive duration.",
                t_wall0,
                eff_detect_thresh_km,
            )

        canon_sol = integrate_orbit_dop853(
            start_utc=obs_start,
            initial_r_km=c_r0,
            initial_v_km_s=c_v0,
            duration_seconds=canon_dur,
            dynamics_model=record.canonical_dynamics.dynamics_model,
            k_gcrs=c_k,
            rtol=record.canonical_solver_settings.rtol,
            atol_pos_km=record.canonical_solver_settings.atol_position_km,
            atol_vel_km_s=record.canonical_solver_settings.atol_velocity_km_s,
            max_step_seconds=record.canonical_solver_settings.max_step_seconds,
            max_evaluations=record.canonical_solver_settings.max_evaluations,
            min_radius_km=record.reliability_config.min_supported_radius_km,
            max_radius_km=record.reliability_config.max_supported_radius_km,
            max_steps=record.canonical_solver_settings.max_integration_steps,
            domain_max_depth=record.reliability_config.domain_max_subdivisions,
            domain_max_intervals=record.reliability_config.domain_max_intervals,
            domain_timeout_seconds=record.reliability_config.domain_timeout_seconds,
            max_batch_samples=record.reliability_config.max_batch_eval_samples,
        )
        canon_diag = compute_solution_diagnostics(canon_sol, record.canonical_dynamics.dynamics_model, c_k)

        s0 = record.initial_pre_maneuver_state
        r0 = np.array([s0.position_gcrs_km.x_km, s0.position_gcrs_km.y_km, s0.position_gcrs_km.z_km], dtype=np.float64)
        v0 = np.array(
            [s0.velocity_gcrs_km_s.vx_km_s, s0.velocity_gcrs_km_s.vy_km_s, s0.velocity_gcrs_km_s.vz_km_s],
            dtype=np.float64,
        )
        dv_in = ManeuverDeltaVInput(
            radial_m_s=record.delta_v.radial_m_s,
            along_track_m_s=record.delta_v.along_track_m_s,
            cross_track_m_s=record.delta_v.cross_track_m_s,
        )
        dv_sum = resolve_delta_v(r0, v0, dv_in, max_delta_v_m_s=record.reliability_config.max_delta_v_m_s)
        v_post = v0 + np.array([dv_sum.gcrs_vx_km_s, dv_sum.gcrs_vy_km_s, dv_sum.gcrs_vz_km_s], dtype=np.float64)
        k_gcrs = np.array(record.dynamics.earth_symmetry_axis_gcrs, dtype=np.float64)
        validate_orbital_state(
            r0,
            v_post,
            k_gcrs,
            min_radius_km=record.reliability_config.min_supported_radius_km,
            max_radius_km=record.reliability_config.max_supported_radius_km,
        )

        burn_t = normalize_utc_timestamp(record.burn_time_utc)
        man_dur = (obs_end - burn_t).total_seconds()
        if man_dur <= 0.0:
            return _make_unavailable_screening_result(
                request,
                record,
                FinalAssessmentStatus.INCOMPLETE_SECONDARY_SCREENING,
                ("BURN_AFTER_OBSERVATION_END",),
                "Burn timestamp exceeds screening horizon.",
                t_wall0,
                eff_detect_thresh_km,
            )

        man_sol = integrate_orbit_dop853(
            start_utc=burn_t,
            initial_r_km=r0,
            initial_v_km_s=v_post,
            duration_seconds=man_dur,
            dynamics_model=record.dynamics.dynamics_model,
            k_gcrs=k_gcrs,
            rtol=record.solver_settings.rtol,
            atol_pos_km=record.solver_settings.atol_position_km,
            atol_vel_km_s=record.solver_settings.atol_velocity_km_s,
            max_step_seconds=record.solver_settings.max_step_seconds,
            max_evaluations=record.solver_settings.max_evaluations,
            min_radius_km=record.reliability_config.min_supported_radius_km,
            max_radius_km=record.reliability_config.max_supported_radius_km,
            max_steps=record.solver_settings.max_integration_steps,
            domain_max_depth=record.reliability_config.domain_max_subdivisions,
            domain_max_intervals=record.reliability_config.domain_max_intervals,
            domain_timeout_seconds=record.reliability_config.domain_timeout_seconds,
            max_batch_samples=record.reliability_config.max_batch_eval_samples,
        )
        man_diag = compute_solution_diagnostics(man_sol, record.dynamics.dynamics_model, k_gcrs)
        recon_sec = time.monotonic() - t_recon0
        dyn_evals = canon_sol.solver_evals + man_sol.solver_evals

        if (
            canon_sol.status != IntegrationStatus.COMPLETED
            or man_sol.status != IntegrationStatus.COMPLETED
            or not canon_diag[0]
            or not man_diag[0]
        ):
            return _make_unavailable_screening_result(
                request,
                record,
                FinalAssessmentStatus.RECONSTRUCTION_UNAVAILABLE,
                ("TRAJECTORY_RECONSTRUCTION_FAILED",),
                "Trajectory reconstruction failed numerical integration or diagnostics.",
                t_wall0,
                eff_detect_thresh_km,
            )

        p_can_bt, _ = canon_sol.evaluate_timestamps([burn_t])
        p_man_bt, _ = man_sol.evaluate_timestamps([burn_t])
        recon_pos_err_km = float(np.linalg.norm(p_can_bt[0] - p_man_bt[0]))
        recon_consistent = recon_pos_err_km <= config.OPTIMIZATION_CROSS_BURN_POS_TOL_KM

        def _man_composite_eval(ts: Sequence[datetime]) -> Tuple[np.ndarray, np.ndarray]:
            n_ts = len(ts)
            pre_i = [i for i, dt in enumerate(ts) if dt < burn_t]
            post_i = [i for i, dt in enumerate(ts) if dt >= burn_t]
            p_out = np.empty((n_ts, 3), dtype=np.float64)
            v_out = np.empty((n_ts, 3), dtype=np.float64)
            if pre_i:
                pp, vp = canon_sol.evaluate_timestamps([ts[i] for i in pre_i])
                for k, oi in enumerate(pre_i):
                    p_out[oi] = pp[k]
                    v_out[oi] = vp[k]
            if post_i:
                pp, vp = man_sol.evaluate_timestamps([ts[i] for i in post_i])
                for k, oi in enumerate(post_i):
                    p_out[oi] = pp[k]
                    v_out[oi] = vp[k]
            return p_out, v_out

        t_broad0 = time.monotonic()
        catalog_all = snap.materialize_records()
        target_id = record.target_record_snapshot.norad_cat_id
        orig_sec_id = record.secondary_record_snapshot.norad_cat_id
        target_rec = maneuver_service._frozen_snapshot_to_record(record.target_record_snapshot)
        eligible_catalog = [r for r in catalog_all if r.norad_cat_id != target_id]
        excluded_count = len(catalog_all) - len(eligible_catalog)

        step_sec = (
            max(10, config.SECONDARY_COARSE_STEP_SECONDS // 2)
            if request.profile == SecondaryScreeningProfile.EXTENDED
            else config.SECONDARY_COARSE_STEP_SECONDS
        )
        base_coarse = orbit_service.generate_trajectory_timestamps(
            start_time=obs_start,
            duration_hours=canon_dur / 3600.0,
            step_seconds=step_sec,
        )
        inserted_burn = obs_start < burn_t < obs_end and burn_t not in base_coarse
        if inserted_burn:
            coarse_times = sorted(set(base_coarse) | {burn_t})
        else:
            coarse_times = list(base_coarse)
        n_t = len(coarse_times)

        p_nom_c, _ = canon_sol.evaluate_timestamps(coarse_times)
        p_man_c, _ = _man_composite_eval(coarse_times)

        dt_arr = np.array(
            [(coarse_times[k + 1] - coarse_times[k]).total_seconds() for k in range(n_t - 1)],
            dtype=np.float64,
        )
        a_heur = config.SECONDARY_HEURISTIC_ACCEL_BOUND_KM_S2
        pad_arr = (0.125 * a_heur * (dt_arr * dt_arr))[None, :]
        thresh_pad = eff_detect_thresh_km + pad_arr

        prop_evals = [0]
        ca_evals = [0]
        heur_excl_total = 0
        fully_assessed = 0
        partially_assessed = 0
        unexamined = 0
        total_invalid_ints = 0
        total_unresolved_ints = 0
        budget_hit = False
        orig_comparison: Optional[SecondaryEncounterComparison] = None
        secondary_comparisons: List[SecondaryEncounterComparison] = []
        broad_time_acc = 0.0
        narrow_time_acc = 0.0

        max_chunk_objs = min(
            config.ORBIT_BATCH_OBJECT_CHUNK_SIZE,
            max(1, config.ORBIT_BATCH_MAX_OBJECT_TIME_SAMPLES // max(1, n_t)),
        )

        for c_start in range(0, len(eligible_catalog), max_chunk_objs):
            c_recs = eligible_catalog[c_start : c_start + max_chunk_objs]
            if (time.monotonic() - t_wall0) >= request.max_wall_clock_seconds or _shutdown_flag.is_set():
                budget_hit = True
                unexamined += len(eligible_catalog) - c_start
                break

            t_b_chunk = time.monotonic()
            chunk_key = (
                record.dataset_id,
                record.dataset_metadata_digest,
                # Different maneuver targets remove different rows from this catalog.
                tuple(r.norad_cat_id for r in c_recs),
                obs_start,
                obs_end,
                step_sec,
                # An off-grid burn adds a propagation sample specific to this finalist.
                burn_t if inserted_burn else None,
            )
            with _sec_lock:
                c_cached = _catalog_coarse_cache.get(chunk_key)
                if c_cached is not None:
                    _catalog_coarse_cache.move_to_end(chunk_key)
            if c_cached is not None:
                c_pos, _, c_valid, _ = c_cached
            else:
                b_chunk = orbit_service.propagate_batch(c_recs, coarse_times)
                prop_evals[0] += len(c_recs) * n_t
                c_pos = b_chunk.positions_km
                c_valid = b_chunk.validity_mask
                c_bytes = c_pos.nbytes + b_chunk.velocities_km_s.nbytes + c_valid.nbytes
                with _sec_lock:
                    _catalog_coarse_cache[chunk_key] = (c_pos, b_chunk.velocities_km_s, c_valid, c_bytes)
                    _catalog_coarse_cache.move_to_end(chunk_key)
                    max_cache_bytes = int(config.SECONDARY_MAX_MEMORY_MB * 1024 * 1024 * 0.5)
                    while (
                        len(_catalog_coarse_cache) > 16
                        or sum(v[3] for v in _catalog_coarse_cache.values()) > max_cache_bytes
                    ) and len(_catalog_coarse_cache) > 1:
                        _catalog_coarse_cache.popitem(last=False)

            ep_valid = c_valid[:, :-1] & c_valid[:, 1:]
            total_invalid_ints += int(np.sum(~ep_valid))

            def _chunk_keep(p_prim: np.ndarray) -> Tuple[np.ndarray, int]:
                accelerated = compute_engine.mask("chord", c_pos, p_prim, thresh_pad.ravel(), None)
                if accelerated is not None:
                    keep = (~ep_valid) | accelerated
                    return keep, int(np.sum(ep_valid & (~keep)))
                dr = c_pos - p_prim[None, :, :]
                dr0 = dr[:, :-1, :]
                dr1 = dr[:, 1:, :]
                d_diff = dr1 - dr0
                d_diff_sq = np.sum(d_diff * d_diff, axis=2)
                dot_0 = np.sum(dr0 * d_diff, axis=2)
                s = np.where(d_diff_sq > 1e-24, np.clip(-dot_0 / np.maximum(d_diff_sq, 1e-24), 0.0, 1.0), 0.0)
                closest = dr0 + s[:, :, None] * d_diff
                d_chord = np.sqrt(np.sum(closest * closest, axis=2))
                keep = (~ep_valid) | (d_chord <= thresh_pad)
                return keep, int(np.sum(ep_valid & (~keep)))

            keep_nom, h_nom = _chunk_keep(p_nom_c)
            keep_man, h_man = _chunk_keep(p_man_c)
            heur_excl_total += h_nom + h_man
            broad_time_acc += time.monotonic() - t_b_chunk

            t_n_chunk = time.monotonic()
            for local_i, sec_rec in enumerate(c_recs):
                is_orig = sec_rec.norad_cat_id == orig_sec_id
                has_nom_k = bool(keep_nom[local_i].any())
                has_man_k = bool(keep_man[local_i].any())
                if not is_orig and not has_nom_k and not has_man_k:
                    if bool(c_valid[local_i].all()):
                        fully_assessed += 1
                    else:
                        partially_assessed += 1
                    continue

                if (time.monotonic() - t_wall0) >= request.max_wall_clock_seconds or _shutdown_flag.is_set():
                    budget_hit = True
                    unexamined += len(c_recs) - local_i + (len(eligible_catalog) - (c_start + len(c_recs)))
                    break

                nom_wins = _merge_interval_indices(np.where(keep_nom[local_i])[0], coarse_times, pad_steps=1)
                man_wins = _merge_interval_indices(np.where(keep_man[local_i])[0], coarse_times, pad_steps=1)
                if is_orig and not nom_wins:
                    nom_wins = [(obs_start, obs_end)]
                if is_orig and not man_wins:
                    man_wins = [(obs_start, obs_end)]

                ref_thresh = eff_detect_thresh_km if not is_orig else max(eff_detect_thresh_km, 100.0)
                nom_encs, n_unres, n_inv = _refine_object_encounters(
                    canon_sol.evaluate_timestamps,
                    sec_rec,
                    nom_wins,
                    ref_thresh,
                    burn_t,
                    record.conjunction_original_tca_utc,
                    ca_evals,
                    prop_evals,
                )
                man_encs, m_unres, m_inv = _refine_object_encounters(
                    _man_composite_eval,
                    sec_rec,
                    man_wins,
                    ref_thresh,
                    burn_t,
                    record.conjunction_original_tca_utc,
                    ca_evals,
                    prop_evals,
                )
                total_unresolved_ints += n_unres + m_unres
                total_invalid_ints += n_inv + m_inv
                obj_complete = (n_unres + m_unres + n_inv + m_inv) == 0 and bool(c_valid[local_i].all())
                if obj_complete:
                    fully_assessed += 1
                else:
                    partially_assessed += 1

                comps = _associate_encounters(
                    nom_encs,
                    man_encs,
                    sec_rec,
                    target_rec,
                    record.dataset_id,
                    record.evaluation_reference_time_utc,
                    is_orig,
                    request.secondary_threshold_km,
                    request.min_secondary_separation_km,
                    request.max_acceptable_risk_level,
                    obj_complete,
                )
                if is_orig:
                    if comps:
                        orig_comparison = min(
                            comps,
                            key=lambda c: c.maneuvered_separation_km if c.maneuvered_separation_km is not None else float("inf"),
                        )
                else:
                    secondary_comparisons.extend(comps)
            narrow_time_acc += time.monotonic() - t_n_chunk
            if budget_hit:
                break

        newly_intro = sum(1 for c in secondary_comparisons if c.association_status == EncounterAssociationStatus.NEWLY_INTRODUCED)
        worsened = sum(1 for c in secondary_comparisons if c.association_status == EncounterAssociationStatus.WORSENED_EXISTING)
        improved = sum(1 for c in secondary_comparisons if c.association_status == EncounterAssociationStatus.IMPROVED_EXISTING)
        conflicts = sum(1 for c in secondary_comparisons if c.violates_secondary_constraint)

        sec_risks = [c.maneuvered_risk_assessment for c in secondary_comparisons if c.maneuvered_risk_assessment is not None]
        max_risk_score = max((r.risk_score for r in sec_risks), default=None)
        max_risk_level = (
            max((r.risk_classification for r in sec_risks), key=lambda lvl: _RISK_ORDER[lvl]) if sec_risks else None
        )

        sorted_secondary = sorted(
            secondary_comparisons,
            key=lambda c: (
                not c.violates_secondary_constraint,
                c.maneuvered_separation_km if c.maneuvered_separation_km is not None else float("inf"),
                c.secondary_norad_id,
            ),
        )
        max_out = config.SECONDARY_MAX_OUTPUT_ENCOUNTERS
        truncated_cnt = max(0, len(sorted_secondary) - max_out)
        returned_secondary = tuple(sorted_secondary[:max_out])

        is_incomplete = (
            budget_hit
            or partially_assessed > 0
            or horizon_incomplete
            or unexamined > 0
            or total_unresolved_ints > 0
            or total_invalid_ints > 0
            or snap.missing_required_cat
        )
        completeness = (
            ScreeningCompleteness.FAILED
            if (fully_assessed == 0 and partially_assessed == 0 and len(eligible_catalog) > 0)
            else (ScreeningCompleteness.PARTIAL if (is_incomplete or partially_assessed > 0) else ScreeningCompleteness.COMPLETE)
        )

        recon_sep_err: Optional[float] = None
        recon_tca_err: Optional[float] = None
        if orig_comparison is not None and record.post_maneuver_closest_approach.minimum_separation_km is not None:
            if orig_comparison.maneuvered_separation_km is not None:
                recon_sep_err = abs(
                    orig_comparison.maneuvered_separation_km - record.post_maneuver_closest_approach.minimum_separation_km
                )
            if orig_comparison.maneuvered_tca_utc is not None and record.post_maneuver_closest_approach.tca_utc is not None:
                recon_tca_err = abs(
                    (orig_comparison.maneuvered_tca_utc - record.post_maneuver_closest_approach.tca_utc).total_seconds()
                )

        reason_codes: List[str] = []
        if record.suitability_status != SimulationSuitabilityStatus.SUITABLE_FOR_FURTHER_ASSESSMENT:
            reason_codes.append("PHASE4B_VALIDATION_REQUIRED")
        if record.candidate_status in {CandidateStatus.INVALID, CandidateStatus.UNSUITABLE}:
            reason_codes.append("PHASE4C_CANDIDATE_UNSUITABLE")
        if not recon_consistent:
            reason_codes.append("RECONSTRUCTION_CONTINUITY_EXCEEDED")
        if is_incomplete:
            reason_codes.append("INCOMPLETE_SECONDARY_COVERAGE")
        if conflicts > 0:
            reason_codes.append("SECONDARY_CONSTRAINT_VIOLATED")
        if orig_comparison is None or orig_comparison.maneuvered_separation_km is None:
            reason_codes.append("ORIGINAL_ENCOUNTER_UNAVAILABLE")
        elif orig_comparison.maneuvered_separation_km < eff_target:
            reason_codes.append("ORIGINAL_TARGET_NOT_MET")

        if record.candidate_status in {CandidateStatus.INVALID, CandidateStatus.UNSUITABLE}:
            final_status = FinalAssessmentStatus.UNSUITABLE_CANDIDATE
        elif (
            record.suitability_status != SimulationSuitabilityStatus.SUITABLE_FOR_FURTHER_ASSESSMENT
            or record.candidate_status == CandidateStatus.REQUIRES_ADDITIONAL_VALIDATION
            or not recon_consistent
        ):
            final_status = FinalAssessmentStatus.REQUIRES_ADDITIONAL_VALIDATION
        elif is_incomplete or orig_comparison is None or orig_comparison.maneuvered_separation_km is None:
            final_status = FinalAssessmentStatus.INCOMPLETE_SECONDARY_SCREENING
        elif conflicts > 0:
            final_status = FinalAssessmentStatus.SCREENED_CANDIDATE_SECONDARY_CONFLICT
        elif orig_comparison.maneuvered_separation_km < eff_target:
            final_status = FinalAssessmentStatus.SCREENED_CANDIDATE_BELOW_ORIGINAL_TARGET
        elif _is_final_acceptable(
            record,
            recon_consistent,
            horizon_incomplete,
            completeness,
            total_invalid_ints,
            total_unresolved_ints,
            orig_comparison,
            eff_target,
            conflicts,
        ):
            final_status = FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS
        else:
            final_status = FinalAssessmentStatus.INCOMPLETE_SECONDARY_SCREENING

        coverage = CatalogCoverageSummary(
            objects_considered=len(catalog_all),
            eligible_objects=len(eligible_catalog),
            excluded_objects=excluded_count,
            fully_assessed_objects=fully_assessed,
            partially_assessed_objects=partially_assessed,
            unexamined_objects=unexamined,
            invalid_intervals=total_invalid_ints,
            unresolved_intervals=total_unresolved_ints,
            conservative_exclusions=0,
            heuristic_exclusions=heur_excl_total,
            broad_phase_time_seconds=broad_time_acc,
            narrow_phase_time_seconds=narrow_time_acc,
            reconstruction_time_seconds=recon_sec,
            propagation_evaluations=prop_evals[0],
            dynamics_evaluations=dyn_evals,
            closest_approach_evaluations=ca_evals[0],
            served_from_cache=False,
        )

        res = SecondaryScreeningResult(
            screening_id=uuid.uuid4().hex[:16],
            computation_id=comp_id,
            finalist_ref_id=request.finalist_ref_id,
            candidate_id=record.candidate_id,
            dataset_id=record.dataset_id,
            dataset_metadata_digest=record.dataset_metadata_digest,
            target_norad_id=target_id,
            burn_time_utc=burn_t,
            delta_v=record.delta_v,
            observation_start_utc=obs_start,
            observation_end_utc=obs_end,
            secondary_threshold_km=request.secondary_threshold_km,
            effective_detection_threshold_km=eff_detect_thresh_km,
            min_secondary_separation_km=request.min_secondary_separation_km,
            max_acceptable_risk_level=request.max_acceptable_risk_level,
            bound_target_original_separation_km=bound_target,
            effective_target_original_separation_km=eff_target,
            final_status=final_status,
            capability_status=ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL,
            original_encounter_comparison=orig_comparison,
            secondary_encounters=returned_secondary,
            total_secondary_encounters_detected=len(sorted_secondary),
            truncated_secondary_encounters=truncated_cnt,
            newly_introduced_count=newly_intro,
            worsened_existing_count=worsened,
            improved_existing_count=improved,
            conflict_count=conflicts,
            max_secondary_risk_score=max_risk_score,
            max_secondary_risk_level=max_risk_level,
            coverage=coverage,
            completeness=completeness,
            reconstruction_consistency_passed=recon_consistent,
            reconstruction_position_error_km=recon_pos_err_km,
            reconstruction_separation_error_km=recon_sep_err,
            reconstruction_tca_error_seconds=recon_tca_err,
            numerical_diagnostics=record.numerical_diagnostics,
            model_disagreement=record.model_disagreement,
            reason_codes=tuple(reason_codes),
            total_computation_time_seconds=time.monotonic() - t_wall0,
            cleanup_time_seconds=0.0,
            peak_engine_owned_bytes=maneuver_service.get_resource_stats()["total_engine_owned_bytes"],
            secondary_screening_algorithm_version=SECONDARY_SCREENING_ALGORITHM_VERSION,
            final_assessment_algorithm_version=FINAL_ASSESSMENT_ALGORITHM_VERSION,
            not_yet_secondary_screened=False,
            expires_at_utc=datetime.now(timezone.utc) + timedelta(seconds=config.SECONDARY_RESULT_TTL_SECONDS),
            warnings=snap.snapshot_warnings,
            scientific_limitations=_SECONDARY_LIMITATIONS,
        )

        if completeness == ScreeningCompleteness.COMPLETE and not budget_hit:
            est_res_bytes = max(1024, len(res.model_dump_json()))
            with _sec_lock:
                if _sec_cache_gen == start_gen:
                    _sec_cache[cache_key] = (time.monotonic(), res, est_res_bytes)
                    _sec_cache.move_to_end(cache_key)
                    while len(_sec_cache) > config.SECONDARY_RESULT_CACHE_MAX_SIZE:
                        _sec_cache.popitem(last=False)

        return res
    finally:
        if permit_acquired:
            _release_screening_permit(est_temp_bytes)
        optimization_service.unpin_finalist_reconstruction(request.finalist_ref_id)


def _make_unavailable_screening_result(
    request: SecondaryScreeningRequest,
    record: FinalistReconstructionRecord,
    status: FinalAssessmentStatus,
    reason_codes: Tuple[str, ...],
    warning_msg: str,
    t_wall0: float,
    eff_detect_thresh_km: float = 15.0,
) -> SecondaryScreeningResult:
    return SecondaryScreeningResult(
        screening_id=uuid.uuid4().hex[:16],
        computation_id=hashlib.sha256(f"{record.candidate_id}|{status.value}".encode("utf-8")).hexdigest()[:16],
        finalist_ref_id=request.finalist_ref_id,
        candidate_id=record.candidate_id,
        dataset_id=record.dataset_id,
        dataset_metadata_digest=record.dataset_metadata_digest,
        target_norad_id=record.target_record_snapshot.norad_cat_id,
        burn_time_utc=record.burn_time_utc,
        delta_v=record.delta_v,
        observation_start_utc=record.canonical_observation_start_utc,
        observation_end_utc=record.canonical_observation_end_utc,
        secondary_threshold_km=request.secondary_threshold_km,
        effective_detection_threshold_km=eff_detect_thresh_km,
        min_secondary_separation_km=request.min_secondary_separation_km,
        max_acceptable_risk_level=request.max_acceptable_risk_level,
        bound_target_original_separation_km=record.bound_target_separation_km,
        effective_target_original_separation_km=max(
            record.bound_target_separation_km,
            request.target_original_separation_km or record.bound_target_separation_km,
        ),
        final_status=status,
        coverage=CatalogCoverageSummary(),
        completeness=ScreeningCompleteness.FAILED,
        numerical_diagnostics=record.numerical_diagnostics,
        model_disagreement=record.model_disagreement,
        reason_codes=reason_codes,
        total_computation_time_seconds=time.monotonic() - t_wall0,
        peak_engine_owned_bytes=maneuver_service.get_resource_stats()["total_engine_owned_bytes"],
        secondary_screening_algorithm_version=SECONDARY_SCREENING_ALGORITHM_VERSION,
        final_assessment_algorithm_version=FINAL_ASSESSMENT_ALGORITHM_VERSION,
        not_yet_secondary_screened=True,
        expires_at_utc=datetime.now(timezone.utc) + timedelta(seconds=config.SECONDARY_RESULT_TTL_SECONDS),
        warnings=(warning_msg,),
        scientific_limitations=_SECONDARY_LIMITATIONS,
    )


def _search_evidence(req: OptimizationRequest, result: OptimizationResult, event: ConjunctionEvent,
                     dynamics: DynamicsModelType) -> Optional[SearchEvidence]:
    nominal = result.nominal_reference
    if nominal is None:
        return None
    outcomes = {}
    valid = []
    for candidate in result.all_candidates:
        key = candidate.candidate_status.value
        outcomes[key] = outcomes.get(key, 0) + 1
        distance = candidate.post_maneuver_closest_approach.minimum_separation_km
        if distance is not None and optimization_service._is_suitable_candidate(candidate):
            valid.append(distance)
    return SearchEvidence(
        requested=req, dynamics=dynamics,
        demonstration=orbit_service.KESSLER_DEMO_REFERENCE_TIME is not None,
        effective_start_utc=nominal.evaluation_window_start_utc,
        assessment_end_utc=nominal.evaluation_window_end_utc,
        candidate_limit=(config.OPTIMIZATION_EXTENDED_MAX_CANDIDATES if req.search_profile == "extended"
                         else config.OPTIMIZATION_DEFAULT_MAX_CANDIDATES),
        burn_times_tested=len({c.burn_time_utc for c in result.all_candidates}),
        omitted_dimensions=result.omitted_dimensions, outcomes=outcomes,
        freshness=tuple("stale" if obj.data_source_status == "stale" else obj.freshness
                        for obj in (event.object_a, event.object_b)),
        best_valid_minimum_km=max(valid, default=None),
    )


def run_public_optimization(
    conjunction: ConjunctionEvent,
    completeness: Optional[ScreeningCompleteness],
    opt_req: OptimizationRequest,
    dynamics_model: DynamicsModelType = DynamicsModelType.CENTRAL_PLUS_J2,
    evaluation_reference_time_utc: Optional[datetime] = None,
) -> PublicManeuverOptimizeResponse:
    opt_res = optimization_service.optimize_avoidance_maneuver(
        opt_req,
        conjunction,
        conjunction_screening_completeness=completeness,
        evaluation_reference_time_utc=evaluation_reference_time_utc,
        dynamics_model=dynamics_model,
    )
    fin_summaries = tuple(
        PublicFinalistSummary(
            finalist_ref_id=f.reconstruction_id,
            candidate_id=f.candidate_id,
            burn_time_utc=f.burn_time_utc,
            delta_v=f.delta_v,
            post_maneuver_closest_approach=f.post_maneuver_closest_approach,
            suitability_status=f.suitability_status,
            candidate_status=f.candidate_status,
            not_yet_secondary_screened=True,
            expires_at_utc=f.expires_at_utc,
        )
        for f in opt_res.finalist_reconstructions
    )
    rid = uuid.uuid4().hex[:16]
    exp = datetime.now(timezone.utc) + timedelta(seconds=config.SECONDARY_RESULT_TTL_SECONDS)
    pub_resp = PublicManeuverOptimizeResponse(
        dataset_id=conjunction.dataset_id,
        result_id=rid,
        search_evidence=_search_evidence(opt_req, opt_res, conjunction, dynamics_model),
        optimization_id=opt_res.optimization_id,
        status=opt_res.status,
        nominal_reference=opt_res.nominal_reference,
        candidates_evaluated=opt_res.candidates_evaluated,
        candidates_suitable=opt_res.candidates_suitable,
        candidates_pareto_optimal=opt_res.candidates_pareto_optimal,
        pareto_frontier=opt_res.pareto_frontier,
        selected_min_dv=opt_res.selected_min_dv,
        selected_max_separation=opt_res.selected_max_separation,
        selected_balanced=opt_res.selected_balanced,
        selected_below_target=opt_res.selected_below_target,
        all_candidates=opt_res.all_candidates,
        finalist_references=fin_summaries,
        total_computation_time_seconds=opt_res.total_computation_time_seconds,
        global_budget_exhausted=opt_res.global_budget_exhausted,
        algorithm_version=opt_res.algorithm_version,
        expires_at_utc=exp,
        warnings=opt_res.warnings,
        scientific_limitations=opt_res.scientific_limitations,
    )
    register_public_result(
        PublicResultEnvelope(
            result_id=rid,
            result_type="optimization",
            expires_at_utc=exp,
            dependent_reconstruction_ids=tuple(f.reconstruction_id for f in opt_res.finalist_reconstructions),
            optimization_result=pub_resp,
        )
    )
    return pub_resp


@compute_engine.coordinated("assess_maneuver_end_to_end", maneuver_service.ManeuverOverloadError)
def assess_maneuver_end_to_end(
    request: FinalManeuverAssessmentRequest,
    conjunction: Optional[ConjunctionEvent] = None,
    screening_completeness: Optional[ScreeningCompleteness] = None,
    evaluation_reference_time_utc: Optional[datetime] = None,
    stop_on_first_acceptable: bool = True,
) -> FinalManeuverAssessmentResponse:
    t_wall0 = time.monotonic()
    deadline = t_wall0 + request.max_wall_clock_seconds
    risk_det_km = _compute_effective_risk_threshold_km(request.max_acceptable_risk_level)
    eff_detect = max(request.secondary_threshold_km, request.min_secondary_separation_km, risk_det_km)
    if eff_detect > config.COLLISION_MAX_THRESHOLD_KM:
        raise InvalidParametersError("Effective secondary detection threshold exceeds COLLISION_MAX_THRESHOLD_KM.")

    if conjunction is None:
        conjunction, screening_completeness = collision_service.resolve_trusted_conjunction_by_id(
            request.conjunction_event_id, request.dataset_id
        )

    if request.conjunction_event_id != conjunction.event_id or (
        request.dataset_id is not None and request.dataset_id != conjunction.dataset_id
    ):
        raise InvalidParametersError("Requested encounter does not match trusted dataset.")

    eval_ref = (
        normalize_utc_timestamp(evaluation_reference_time_utc)
        if evaluation_reference_time_utc is not None
        else (
            normalize_utc_timestamp(orbit_service.KESSLER_DEMO_REFERENCE_TIME)
            if orbit_service.KESSLER_DEMO_REFERENCE_TIME is not None
            else datetime.now(timezone.utc)
        )
    )
    orig_risk = risk_service.assess_conjunction(
        conjunction, screening_completeness=screening_completeness, reference_time=eval_ref
    )

    rem_opt = max(1e-6, deadline - time.monotonic())
    opt_req = OptimizationRequest(
        target_norad_id=request.target_norad_id,
        secondary_norad_id=request.secondary_norad_id,
        conjunction_event_id=conjunction.event_id,
        burn_window_start_utc=request.burn_window_start_utc,
        burn_window_end_utc=request.burn_window_end_utc,
        evaluation_horizon_hours=request.evaluation_horizon_hours,
        min_delta_v_m_s=request.min_delta_v_m_s,
        max_delta_v_m_s=request.max_delta_v_m_s,
        target_separation_km=request.target_separation_km,
        search_profile=request.search_profile,
        max_candidates=request.max_candidates,
        lead_time_seconds=request.lead_time_seconds,
        permitted_directions=request.permitted_directions,
        max_wall_clock_seconds=rem_opt,
    )
    # Even a search with no finalists must report the original metadata digest.
    try:
        evidence, lease = collision_service.acquire_trusted_conjunction_evidence(conjunction)
    except ValueError as exc:
        raise InvalidParametersError("Original encounter expired. Rerun screening.") from exc
    try:
        dataset_id = evidence.dataset_id
        meta_digest = evidence.metadata_digest
        opt_res = optimization_service.optimize_avoidance_maneuver(
            opt_req,
            conjunction,
            conjunction_screening_completeness=screening_completeness,
            evaluation_reference_time_utc=eval_ref,
            dynamics_model=request.dynamics_model,
        )
        target_obj = (
            conjunction.object_a if conjunction.object_a.norad_cat_id == request.target_norad_id else conjunction.object_b
        )
    finally:
        collision_service.release_trusted_evidence_lease(lease)

    evaluated_screens: List[SecondaryScreeningResult] = []
    selected_cand: Optional[CandidateResult] = None
    selected_screen: Optional[SecondaryScreeningResult] = None
    final_status = FinalAssessmentStatus.FAILED
    reason_codes: List[str] = []
    unprocessed_finalists = 0
    assess_comp = "complete"

    if opt_res.status == OptimizationStatus.NO_MANEUVER_NEEDED:
        final_status = FinalAssessmentStatus.NO_MANEUVER_NEEDED
        reason_codes.append("NOMINAL_MEETS_ORIGINAL_TARGET")
    elif opt_res.status == OptimizationStatus.FAILED:
        final_status = FinalAssessmentStatus.FAILED
        reason_codes.append("OPTIMIZATION_FAILED")
    else:
        fin_pool = [
            f
            for f in opt_res.finalist_reconstructions
            if f.candidate_status == CandidateStatus.SUITABLE_TARGET_MET
        ]
        fin_pool.sort(key=lambda f: (f.delta_v.magnitude_m_s, f.burn_time_utc, f.candidate_id))
        fin_pool = fin_pool[: request.max_finalists_to_screen]

        cand_by_id = {c.candidate_id: c for c in opt_res.all_candidates}
        acceptable_pairs: List[Tuple[CandidateResult, SecondaryScreeningResult]] = []

        for idx_f, f_rec in enumerate(fin_pool):
            rem_sec = deadline - time.monotonic()
            if rem_sec <= 0.0:
                unprocessed_finalists = len(fin_pool) - idx_f
                break
            sec_req = SecondaryScreeningRequest(
                finalist_ref_id=f_rec.reconstruction_id,
                screening_horizon_hours=(
                    f_rec.canonical_observation_end_utc - f_rec.canonical_observation_start_utc
                ).total_seconds() / 3600.0,
                secondary_threshold_km=request.secondary_threshold_km,
                min_secondary_separation_km=request.min_secondary_separation_km,
                max_acceptable_risk_level=request.max_acceptable_risk_level,
                target_original_separation_km=request.target_separation_km,
                max_wall_clock_seconds=min(config.SECONDARY_MAX_WALL_CLOCK_SECONDS, rem_sec),
            )
            try:
                scr_res = screen_finalist_secondary_conjunctions(sec_req)
            except BaseException:
                # No public result will own this search's evidence and snapshot leases.
                for finalist in opt_res.finalist_reconstructions:
                    optimization_service.release_finalist_reconstruction(finalist)
                raise
            evaluated_screens.append(scr_res)
            if scr_res.final_status == FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS:
                c_obj = cand_by_id.get(f_rec.candidate_id)
                if c_obj is not None:
                    acceptable_pairs.append((c_obj, scr_res))
                if stop_on_first_acceptable:
                    unprocessed_finalists = len(fin_pool) - (idx_f + 1)
                    break

        if acceptable_pairs:
            acceptable_pairs.sort(
                key=lambda p: (
                    p[0].delta_v.magnitude_m_s,
                    -(p[0].post_maneuver_closest_approach.minimum_separation_km or 0.0),
                    p[0].burn_time_utc,
                    p[0].candidate_id,
                )
            )
            selected_cand, selected_screen = acceptable_pairs[0]
            final_status = FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS
            if opt_res.status == OptimizationStatus.PARTIAL_SEARCH:
                assess_comp = "partial_optimization"
            elif stop_on_first_acceptable and unprocessed_finalists > 0:
                assess_comp = "first_acceptable_selected"
            else:
                assess_comp = "complete_multi_finalist"
        elif unprocessed_finalists > 0 or opt_res.status == OptimizationStatus.PARTIAL_SEARCH:
            final_status = FinalAssessmentStatus.PARTIAL_ASSESSMENT
            assess_comp = "partial"
            reason_codes.append("BUDGET_EXHAUSTED_PARTIAL")
        elif evaluated_screens:
            non_conf_statuses = [s.final_status for s in evaluated_screens]
            if FinalAssessmentStatus.SCREENED_CANDIDATE_SECONDARY_CONFLICT in non_conf_statuses:
                final_status = FinalAssessmentStatus.SCREENED_CANDIDATE_SECONDARY_CONFLICT
            else:
                final_status = non_conf_statuses[-1]
            for s in evaluated_screens:
                for rc in s.reason_codes:
                    if rc not in reason_codes:
                        reason_codes.append(rc)
        else:
            final_status = FinalAssessmentStatus.NO_SUITABLE_CANDIDATE
            reason_codes.append("NO_TARGET_MEETING_SUITABLE_FINALIST")

    rid = uuid.uuid4().hex[:16]
    exp = datetime.now(timezone.utc) + timedelta(seconds=config.SECONDARY_RESULT_TTL_SECONDS)
    resp = FinalManeuverAssessmentResponse(
        result_id=rid,
        assessment_id=uuid.uuid4().hex[:16],
        conjunction_event_id=conjunction.event_id,
        dataset_id=dataset_id,
        dataset_metadata_digest=meta_digest,
        evaluation_reference_time_utc=eval_ref,
        original_catalog_encounter=conjunction,
        original_risk_assessment=orig_risk,
        canonical_nominal_encounter=opt_res.nominal_reference,
        search_evidence=_search_evidence(opt_req, opt_res, conjunction, request.dynamics_model),
        optimization_status=opt_res.status,
        candidates_evaluated=opt_res.candidates_evaluated,
        candidates_suitable=opt_res.candidates_suitable,
        selected_candidate=selected_cand,
        selected_burn_time_utc=selected_cand.burn_time_utc if selected_cand else None,
        selected_delta_v=selected_cand.delta_v if selected_cand else None,
        original_tca_utc=conjunction.tca_utc,
        maneuvered_tca_utc=(
            selected_cand.post_maneuver_closest_approach.tca_utc if selected_cand else None
        ),
        representation_consistent_improvement_km=(
            selected_cand.separation_improvement_km if selected_cand else None
        ),
        secondary_screening=selected_screen,
        newly_introduced_encounters=(
            tuple(
                c
                for c in selected_screen.secondary_encounters
                if c.association_status == EncounterAssociationStatus.NEWLY_INTRODUCED
            )
            if selected_screen
            else ()
        ),
        worsened_existing_encounters=(
            tuple(
                c
                for c in selected_screen.secondary_encounters
                if c.association_status == EncounterAssociationStatus.WORSENED_EXISTING
            )
            if selected_screen
            else ()
        ),
        evaluated_finalist_outcomes=tuple(evaluated_screens),
        unprocessed_finalists_count=unprocessed_finalists,
        assessment_completeness=assess_comp,
        catalog_coverage=selected_screen.coverage if selected_screen else None,
        screening_completeness=selected_screen.completeness if selected_screen else None,
        candidate_suitability=selected_cand.suitability_status if selected_cand else None,
        final_status=final_status,
        numerical_diagnostics=selected_screen.numerical_diagnostics if selected_screen else None,
        model_disagreement=selected_screen.model_disagreement if selected_screen else None,
        data_freshness=target_obj.freshness,
        data_source_status=target_obj.data_source_status,
        execution_time_seconds=time.monotonic() - t_wall0,
        reason_codes=tuple(reason_codes),
        expires_at_utc=exp,
        warnings=opt_res.warnings + (selected_screen.warnings if selected_screen else ()),
        scientific_limitations=_SECONDARY_LIMITATIONS,
        maneuver_algorithm_version=maneuver_service.MANEUVER_ALGORITHM_VERSION,
        optimization_algorithm_version=optimization_service.OPTIMIZATION_ALGORITHM_VERSION,
        secondary_screening_algorithm_version=SECONDARY_SCREENING_ALGORITHM_VERSION,
        final_assessment_algorithm_version=FINAL_ASSESSMENT_ALGORITHM_VERSION,
    )
    register_public_result(
        PublicResultEnvelope(
            result_id=rid,
            result_type="final_assessment",
            expires_at_utc=exp,
            dependent_reconstruction_ids=tuple(f.reconstruction_id for f in opt_res.finalist_reconstructions),
            final_assessment_result=resp,
        )
    )
    return resp
