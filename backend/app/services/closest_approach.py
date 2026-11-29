import math
import time
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.models.maneuver import ImmutableCartesianPosition, ImmutableCartesianVelocity
from app.models.optimization import ClosestApproachResult, ClosestApproachStatus
from app.services.orbit_service import InvalidParametersError, normalize_utc_timestamp

GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0

TrajectoryEvaluator = Callable[[Sequence[datetime]], Tuple[np.ndarray, np.ndarray]]
TrajectoryEvaluatorWithMask = Callable[[Sequence[datetime]], Tuple[np.ndarray, np.ndarray, np.ndarray]]


def _squared_distance_and_derivative(
    p1: np.ndarray, v1: np.ndarray, p2: np.ndarray, v2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    dr = p1 - p2
    dv = v1 - v2
    d2 = np.sum(dr * dr, axis=-1)
    dd2 = 2.0 * np.sum(dr * dv, axis=-1)
    return d2, dd2


def _chord_min_distance(dr0: np.ndarray, dr1: np.ndarray) -> float:
    diff = dr1 - dr0
    denom = float(np.dot(diff, diff))
    if denom <= 1e-24:
        return float(np.linalg.norm(dr0))
    s = max(0.0, min(1.0, -float(np.dot(dr0, diff)) / denom))
    return float(np.linalg.norm(dr0 + s * diff))


def find_closest_approach(
    primary_eval: TrajectoryEvaluator,
    secondary_eval_with_mask: TrajectoryEvaluatorWithMask,
    window_start_utc: datetime,
    window_end_utc: datetime,
    initial_scan_points: int = 500,
    max_refinement_iterations: int = 60,
    time_tolerance_seconds: float = 0.005,
    max_function_evaluations: int = 5000,
    max_wall_seconds: float = 5.0,
    required_boundary_times_utc: Sequence[datetime] = (),
    interval_accel_bound_km_s2: Optional[float] = None,
    heuristic_accel_bound_km_s2: Optional[float] = None,
    target_separation_km: Optional[float] = None,
    max_subdivisions: int = 200,
) -> ClosestApproachResult:
    t_start = normalize_utc_timestamp(window_start_utc)
    t_end = normalize_utc_timestamp(window_end_utc)
    span_sec = (t_end - t_start).total_seconds()
    if span_sec <= 0.0:
        raise InvalidParametersError("Closest-approach window must have positive duration.")
    if initial_scan_points < 3:
        raise InvalidParametersError("initial_scan_points must be >= 3.")
    if max_refinement_iterations < 0:
        raise InvalidParametersError("max_refinement_iterations must be >= 0.")
    if not math.isfinite(time_tolerance_seconds) or time_tolerance_seconds <= 0.0:
        raise InvalidParametersError("time_tolerance_seconds must be finite and > 0.")
    if max_function_evaluations < 0:
        raise InvalidParametersError("max_function_evaluations must be >= 0.")

    total_evals = [0]
    t_wall0 = time.monotonic()

    def _has_budget(needed_evals: int = 2) -> bool:
        return (total_evals[0] + needed_evals) <= max_function_evaluations and (
            time.monotonic() - t_wall0
        ) < max_wall_seconds

    state_cache: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = {}
    best_obs: Optional[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    def _update_best_obs(
        t_s: float, p1_row: np.ndarray, v1_row: np.ndarray, p2_row: np.ndarray, v2_row: np.ndarray
    ) -> None:
        nonlocal best_obs
        dr = p1_row - p2_row
        d2_val = float(np.dot(dr, dr))
        if best_obs is None or d2_val < best_obs[1]:
            best_obs = (t_s, d2_val, p1_row.copy(), v1_row.copy(), p2_row.copy(), v2_row.copy())

    def _eval_batch(offsets_sec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ts_list = [t_start + timedelta(seconds=float(s)) for s in offsets_sec]
        p1, v1 = primary_eval(ts_list)
        p2, v2, mask2 = secondary_eval_with_mask(ts_list)
        n_pts = len(ts_list)
        total_evals[0] += n_pts * 2
        if p1.ndim != 2 or p1.shape != (n_pts, 3) or v1.ndim != 2 or v1.shape != (n_pts, 3):
            raise InvalidParametersError("Primary evaluator must return (N, 3) position and velocity arrays.")
        if p2.ndim != 2 or p2.shape != (n_pts, 3) or v2.ndim != 2 or v2.shape != (n_pts, 3):
            raise InvalidParametersError("Secondary evaluator must return (N, 3) position and velocity arrays.")
        if mask2.ndim != 1 or mask2.shape != (n_pts,):
            raise InvalidParametersError("Secondary evaluator mask must have shape (N,).")
        valid = (
            mask2.astype(bool)
            & np.isfinite(p1).all(axis=1)
            & np.isfinite(v1).all(axis=1)
            & np.isfinite(p2).all(axis=1)
            & np.isfinite(v2).all(axis=1)
        )
        for idx_s, t_s in enumerate(offsets_sec):
            t_key = round(float(t_s), 9)
            is_ok = bool(valid[idx_s])
            state_cache[t_key] = (
                p1[idx_s],
                v1[idx_s],
                p2[idx_s],
                v2[idx_s],
                is_ok,
            )
            if is_ok:
                _update_best_obs(float(t_s), p1[idx_s], v1[idx_s], p2[idx_s], v2[idx_s])
        return p1, v1, p2, v2, valid

    def _eval_point_d2(t_s: float) -> Tuple[float, bool]:
        t_key = round(float(t_s), 9)
        cached = state_cache.get(t_key)
        if cached is not None:
            p1_c, _, p2_c, _, ok_c = cached
            if not ok_c:
                return float("inf"), True
            dr = p1_c - p2_c
            return float(np.dot(dr, dr)), True
        if not _has_budget(2):
            return float("inf"), False
        p1_b, v1_b, p2_b, v2_b, val_b = _eval_batch(np.array([float(t_s)], dtype=np.float64))
        if not bool(val_b[0]):
            return float("inf"), True
        dr = p1_b[0] - p2_b[0]
        return float(np.dot(dr, dr)), True

    max_scan_allowed = max_function_evaluations // 2
    if max_scan_allowed < 3:
        return ClosestApproachResult(
            status=ClosestApproachStatus.UNRESOLVED,
            refinement_iterations=0,
            function_evaluations=0,
            has_unresolved_coverage=True,
            unresolved_intervals=1,
            coverage_note="Evaluation budget insufficient for minimum 3-point initial scan.",
            warnings=("Function evaluation budget exhausted before initial scan.",),
        )

    desired_scan = min(initial_scan_points, max(3, int(math.ceil(span_sec / max(time_tolerance_seconds, 0.25))) + 1))
    n_scan = min(desired_scan, max_scan_allowed)
    t_grid = np.linspace(0.0, span_sec, n_scan, dtype=np.float64)

    extra_pts: List[float] = []
    for bt in required_boundary_times_utc:
        bt_norm = normalize_utc_timestamp(bt)
        off = (bt_norm - t_start).total_seconds()
        if 0.0 < off < span_sec:
            extra_pts.append(off)
    if extra_pts:
        combined = np.unique(np.concatenate((t_grid, np.array(extra_pts, dtype=np.float64))))
        if combined.size <= max_scan_allowed:
            t_grid = combined
        else:
            for off in extra_pts:
                idx_near = int(np.argmin(np.abs(t_grid - off)))
                if 0 < idx_near < t_grid.size - 1:
                    t_grid[idx_near] = off
            t_grid = np.unique(t_grid)

    if not _has_budget(t_grid.size * 2):
        return ClosestApproachResult(
            status=ClosestApproachStatus.UNRESOLVED,
            refinement_iterations=0,
            function_evaluations=0,
            has_unresolved_coverage=True,
            unresolved_intervals=1,
            coverage_note="Budget exhausted before initial scan.",
            warnings=("Function evaluation budget exhausted before initial scan.",),
        )

    p1, v1, p2, v2, valid = _eval_batch(t_grid)
    if not valid.any():
        return ClosestApproachResult(
            tca_utc=t_start,
            tca_elapsed_seconds=0.0,
            status=ClosestApproachStatus.PROPAGATION_FAILED,
            refinement_iterations=0,
            function_evaluations=total_evals[0],
            invalid_intervals=max(1, t_grid.size - 1),
            has_invalid_coverage=True,
            coverage_note="All trajectory evaluations failed or were non-finite across search window.",
            warnings=("Trajectory evaluation failed across search window.",),
        )

    assert best_obs is not None
    d2, dd2 = _squared_distance_and_derivative(p1, v1, p2, v2)
    d2_masked = np.where(valid, d2, np.inf)

    invalid_intervals = 0
    conservatively_excluded = 0
    heuristically_excluded = 0
    heuristically_evaluated = 0
    unresolved_intervals = 0
    subdivisions_performed = 0
    warnings: List[str] = []

    candidate_brackets: List[Tuple[float, float]] = []
    scan_budget_short = n_scan < desired_scan
    if scan_budget_short:
        warnings.append("Initial scan resolution was clamped by evaluation budget.")

    active_accel_bound = (
        interval_accel_bound_km_s2 if interval_accel_bound_km_s2 is not None else heuristic_accel_bound_km_s2
    )
    is_certified_bound = interval_accel_bound_km_s2 is not None

    for i in range(t_grid.size - 1):
        if not (valid[i] and valid[i + 1]):
            invalid_intervals += 1
            continue
        t_a = float(t_grid[i])
        t_b = float(t_grid[i + 1])
        h = t_b - t_a
        if h <= 0.0:
            continue

        is_deriv_bracket = dd2[i] < 0.0 and dd2[i + 1] >= 0.0
        is_grid_dip = (
            (i > 0 and valid[i - 1] and d2_masked[i] <= d2_masked[i - 1] and d2_masked[i] <= d2_masked[i + 1])
            or (
                i + 2 < t_grid.size
                and valid[i + 2]
                and d2_masked[i + 1] <= d2_masked[i]
                and d2_masked[i + 1] <= d2_masked[i + 2]
            )
        )
        dr0 = p1[i] - p2[i]
        dr1 = p1[i + 1] - p2[i + 1]
        dv0 = v1[i] - v2[i]
        dv1 = v1[i + 1] - v2[i + 1]
        r_herm = 0.5 * (dr0 + dr1) + (h / 8.0) * (dv0 - dv1)
        d2_herm = float(np.dot(r_herm, r_herm))
        is_hermite_dip = d2_herm < min(float(d2_masked[i]), float(d2_masked[i + 1])) - 1e-12

        if active_accel_bound is not None:
            d_chord = _chord_min_distance(dr0, dr1)
            d_lower = max(0.0, d_chord - 0.125 * active_accel_bound * (h * h))
            best_sep_now = math.sqrt(best_obs[1])
            if d_lower > best_sep_now + 1e-12:
                if is_certified_bound:
                    conservatively_excluded += 1
                else:
                    heuristically_excluded += 1
                continue
            if not is_deriv_bracket and not is_grid_dip:
                if subdivisions_performed < max_subdivisions and _has_budget(6):
                    sub_pts = np.linspace(t_a, t_b, 5)[1:-1]
                    _eval_batch(sub_pts)
                    subdivisions_performed += 1
                    candidate_brackets.append((t_a, t_b))
                else:
                    unresolved_intervals += 1
                continue
            candidate_brackets.append((t_a, t_b))
        else:
            if is_deriv_bracket or is_grid_dip or is_hermite_dip:
                candidate_brackets.append((t_a, t_b))
            else:
                heuristically_evaluated += 1

    if not candidate_brackets:
        g_idx = int(np.argmin(d2_masked))
        lo_i = max(0, g_idx - 1)
        hi_i = min(t_grid.size - 1, g_idx + 1)
        if hi_i > lo_i and valid[lo_i] and valid[hi_i]:
            candidate_brackets.append((float(t_grid[lo_i]), float(t_grid[hi_i])))

    refined_minima: List[Tuple[float, float, int, bool, bool]] = []
    any_budget_exhausted = False

    probe_batches: List[np.ndarray] = []
    probe_meta: List[Tuple[int, np.ndarray]] = []
    for b_idx, (t_lo, t_hi) in enumerate(candidate_brackets):
        if (t_hi - t_lo) > max(time_tolerance_seconds * 4.0, 0.5) and subdivisions_performed < max_subdivisions:
            full_t = np.linspace(t_lo, t_hi, 7)
            probe_batches.append(full_t[1:-1])
            probe_meta.append((b_idx, full_t))
            subdivisions_performed += 1

    if probe_batches:
        all_probe_t = np.concatenate(probe_batches)
        if _has_budget(all_probe_t.size * 2):
            _eval_batch(all_probe_t)
        else:
            probe_meta.clear()

    probe_map = {b_idx: full_t for b_idx, full_t in probe_meta}

    for b_idx, (t_lo, t_hi) in enumerate(candidate_brackets):
        if not _has_budget(2):
            any_budget_exhausted = True
            unresolved_intervals += 1
            warnings.append("Evaluation or wall-clock budget exhausted before completing interval refinement.")
            break

        sub_brackets: List[Tuple[float, float]] = [(t_lo, t_hi)]
        full_t = probe_map.get(b_idx)
        if full_t is not None:
            probe_d2 = []
            for pt in full_t:
                d2_p, _ = _eval_point_d2(float(pt))
                probe_d2.append(d2_p)
            local_subs: List[Tuple[float, float]] = []
            for k in range(1, len(full_t) - 1):
                if probe_d2[k] <= probe_d2[k - 1] and probe_d2[k] <= probe_d2[k + 1]:
                    local_subs.append((float(full_t[k - 1]), float(full_t[k + 1])))
            if local_subs:
                sub_brackets = local_subs

        for sb_lo, sb_hi in sub_brackets:
            if not _has_budget(2):
                any_budget_exhausted = True
                unresolved_intervals += 1
                break
            rt, rd2, iters, conv, is_flat = _golden_section_refine(
                _eval_point_d2,
                sb_lo,
                sb_hi,
                time_tolerance_seconds,
                max_refinement_iterations,
                _has_budget,
            )
            if not conv:
                unresolved_intervals += 1
                any_budget_exhausted = True
            refined_minima.append((rt, rd2, iters, conv, is_flat))

    all_candidates_t_d2: List[Tuple[float, float, int, bool, bool]] = list(refined_minima)
    all_candidates_t_d2.append((best_obs[0], best_obs[1], 0, True, False))
    all_candidates_t_d2.sort(key=lambda x: x[1])

    best_t_sec, best_d2_val, best_iters, best_conv, best_flat = all_candidates_t_d2[0]
    if best_obs[1] < best_d2_val:
        best_t_sec = best_obs[0]
        best_d2_val = best_obs[1]
        best_iters = 0
        best_conv = True
        best_flat = False

    t_key_best = round(float(best_t_sec), 9)
    cached_best = state_cache.get(t_key_best)
    if cached_best is not None and cached_best[4]:
        p1_f, v1_f, p2_f, v2_f, _ = cached_best
    elif _has_budget(2):
        p1_b, v1_b, p2_b, v2_b, val_b = _eval_batch(np.array([float(best_t_sec)], dtype=np.float64))
        if bool(val_b[0]):
            p1_f, v1_f, p2_f, v2_f = p1_b[0], v1_b[0], p2_b[0], v2_b[0]
        else:
            best_t_sec, _, p1_f, v1_f, p2_f, v2_f = best_obs
            any_budget_exhausted = True
    else:
        best_t_sec, _, p1_f, v1_f, p2_f, v2_f = best_obs
        any_budget_exhausted = True
        warnings.append("Final state evaluation skipped due to budget exhaustion; returning best valid sample.")

    sep_km = float(np.linalg.norm(p1_f - p2_f))
    rel_speed = float(np.linalg.norm(v1_f - v2_f))
    tca_dt = normalize_utc_timestamp(t_start + timedelta(seconds=best_t_sec))

    best_obs_sep_km = math.sqrt(best_obs[1])
    best_obs_dt = normalize_utc_timestamp(t_start + timedelta(seconds=best_obs[0]))

    dedup_tol = max(time_tolerance_seconds * 10.0, 1.0)
    unique_refined: List[Tuple[float, float]] = []
    for rt, rd2, _, _, _ in sorted(refined_minima, key=lambda x: x[1]):
        if math.isfinite(rd2) and all(abs(rt - ut) > dedup_tol for ut, _ in unique_refined):
            unique_refined.append((rt, rd2))
    interior_refined = [
        m for m in unique_refined if time_tolerance_seconds < m[0] < (span_sec - time_tolerance_seconds)
    ]

    is_boundary = best_t_sec <= time_tolerance_seconds or best_t_sec >= (span_sec - time_tolerance_seconds)
    has_invalid = invalid_intervals > 0
    has_unresolved = unresolved_intervals > 0 or any_budget_exhausted

    if best_flat:
        warnings.append("Minimum lies in a flat or poorly conditioned region; TCA precision is limited.")

    achieved_tol = time_tolerance_seconds if (best_iters > 0 and best_conv and not best_flat) else None

    is_global = bool(
        interval_accel_bound_km_s2 is not None
        and not has_invalid
        and not has_unresolved
        and not scan_budget_short
        and heuristically_evaluated == 0
    )

    if has_unresolved or (
        target_separation_km is not None
        and has_invalid
    ):
        status = ClosestApproachStatus.UNRESOLVED
    elif len(interior_refined) > 1:
        status = ClosestApproachStatus.MULTIPLE_MINIMA
    elif is_boundary:
        status = ClosestApproachStatus.BOUNDARY_MINIMUM
    else:
        status = ClosestApproachStatus.CONVERGED

    if is_global:
        cov_note = "All intervals verified via conservative acceleration-bounded enclosure or refined to tolerance."
    elif interval_accel_bound_km_s2 is not None:
        cov_note = "Bounded interval search completed with unresolved or invalid intervals remaining."
    elif heuristic_accel_bound_km_s2 is not None:
        cov_note = "Engineering heuristic acceleration-bounded interval filtering applied; global optimality is not certified."
    else:
        cov_note = "Heuristic black-box scan and local refinement without global Lipschitz bound; global optimality is not certified."

    return ClosestApproachResult(
        tca_utc=tca_dt,
        tca_elapsed_seconds=best_t_sec,
        minimum_separation_km=sep_km,
        relative_speed_km_s=rel_speed,
        primary_position_gcrs_km=ImmutableCartesianPosition(
            x_km=float(p1_f[0]), y_km=float(p1_f[1]), z_km=float(p1_f[2])
        ),
        primary_velocity_gcrs_km_s=ImmutableCartesianVelocity(
            vx_km_s=float(v1_f[0]),
            vy_km_s=float(v1_f[1]),
            vz_km_s=float(v1_f[2]),
            speed_km_s=float(np.linalg.norm(v1_f)),
        ),
        secondary_position_gcrs_km=ImmutableCartesianPosition(
            x_km=float(p2_f[0]), y_km=float(p2_f[1]), z_km=float(p2_f[2])
        ),
        secondary_velocity_gcrs_km_s=ImmutableCartesianVelocity(
            vx_km_s=float(v2_f[0]),
            vy_km_s=float(v2_f[1]),
            vz_km_s=float(v2_f[2]),
            speed_km_s=float(np.linalg.norm(v2_f)),
        ),
        best_sampled_separation_km=best_obs_sep_km,
        best_sampled_tca_utc=best_obs_dt,
        status=status,
        refinement_iterations=best_iters,
        function_evaluations=total_evals[0],
        subdivisions_performed=subdivisions_performed,
        achieved_time_tolerance_seconds=achieved_tol,
        is_global_minimum=is_global,
        all_minima_count=max(1, len(unique_refined)),
        refined_local_minimum_count=len(unique_refined),
        conservatively_excluded_intervals=conservatively_excluded,
        heuristically_excluded_intervals=heuristically_excluded,
        heuristically_evaluated_intervals=heuristically_evaluated,
        unresolved_intervals=unresolved_intervals,
        invalid_intervals=invalid_intervals,
        has_invalid_coverage=has_invalid,
        has_unresolved_coverage=has_unresolved,
        coverage_note=cov_note,
        warnings=tuple(warnings),
    )


def find_all_closest_approaches(
    primary_eval: TrajectoryEvaluator,
    secondary_eval_with_mask: TrajectoryEvaluatorWithMask,
    window_start_utc: datetime,
    window_end_utc: datetime,
    threshold_km: float,
    initial_scan_points: int = 200,
    max_refinement_iterations: int = 60,
    time_tolerance_seconds: float = 0.005,
    max_function_evaluations: int = 5000,
    max_wall_seconds: float = 5.0,
    required_boundary_times_utc: Sequence[datetime] = (),
    interval_accel_bound_km_s2: Optional[float] = None,
    heuristic_accel_bound_km_s2: Optional[float] = None,
    max_subdivisions: int = 100,
) -> Tuple[Tuple[ClosestApproachResult, ...], int, int, int]:
    t_start = normalize_utc_timestamp(window_start_utc)
    t_end = normalize_utc_timestamp(window_end_utc)
    span_sec = (t_end - t_start).total_seconds()
    if span_sec <= 0.0:
        raise InvalidParametersError("Closest-approach window must have positive duration.")

    total_evals = [0]
    t_wall0 = time.monotonic()

    def _has_budget(needed_evals: int = 2) -> bool:
        return (total_evals[0] + needed_evals) <= max_function_evaluations and (
            time.monotonic() - t_wall0
        ) < max_wall_seconds

    state_cache: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = {}

    def _eval_batch(offsets_sec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ts_list = [t_start + timedelta(seconds=float(s)) for s in offsets_sec]
        p1, v1 = primary_eval(ts_list)
        p2, v2, mask2 = secondary_eval_with_mask(ts_list)
        n_pts = len(ts_list)
        total_evals[0] += n_pts * 2
        valid = (
            mask2.astype(bool)
            & np.isfinite(p1).all(axis=1)
            & np.isfinite(v1).all(axis=1)
            & np.isfinite(p2).all(axis=1)
            & np.isfinite(v2).all(axis=1)
        )
        for idx_s, t_s in enumerate(offsets_sec):
            t_key = round(float(t_s), 9)
            state_cache[t_key] = (p1[idx_s], v1[idx_s], p2[idx_s], v2[idx_s], bool(valid[idx_s]))
        return p1, v1, p2, v2, valid

    def _eval_point_d2(t_s: float) -> Tuple[float, bool]:
        t_key = round(float(t_s), 9)
        cached = state_cache.get(t_key)
        if cached is not None:
            p1_c, _, p2_c, _, ok_c = cached
            if not ok_c:
                return float("inf"), True
            dr = p1_c - p2_c
            return float(np.dot(dr, dr)), True
        if not _has_budget(2):
            return float("inf"), False
        p1_b, v1_b, p2_b, v2_b, val_b = _eval_batch(np.array([float(t_s)], dtype=np.float64))
        if not bool(val_b[0]):
            return float("inf"), True
        dr = p1_b[0] - p2_b[0]
        return float(np.dot(dr, dr)), True

    max_scan_allowed = max(0, max_function_evaluations // 2)
    if max_scan_allowed < 3:
        return (), 1, 0, 0

    n_scan = min(initial_scan_points, max_scan_allowed, max(3, int(math.ceil(span_sec / 0.5)) + 1))
    t_grid = np.linspace(0.0, span_sec, n_scan, dtype=np.float64)
    extra_pts = []
    for bt in required_boundary_times_utc:
        off = (normalize_utc_timestamp(bt) - t_start).total_seconds()
        if 0.0 < off < span_sec:
            extra_pts.append(off)
    if extra_pts:
        combined = np.unique(np.concatenate((t_grid, np.array(extra_pts, dtype=np.float64))))
        if combined.size <= max_scan_allowed:
            t_grid = combined

    if not _has_budget(t_grid.size * 2):
        return (), 1, 0, 0

    p1, v1, p2, v2, valid = _eval_batch(t_grid)
    if not valid.any():
        return (), 0, max(1, t_grid.size - 1), total_evals[0]

    d2, dd2 = _squared_distance_and_derivative(p1, v1, p2, v2)
    d2_masked = np.where(valid, d2, np.inf)

    active_accel = interval_accel_bound_km_s2 if interval_accel_bound_km_s2 is not None else heuristic_accel_bound_km_s2
    invalid_intervals = 0
    unresolved_intervals = 0
    subdivisions = 0
    brackets: List[Tuple[float, float]] = []

    for i in range(t_grid.size - 1):
        if not (valid[i] and valid[i + 1]):
            invalid_intervals += 1
            continue
        t_a, t_b = float(t_grid[i]), float(t_grid[i + 1])
        h = t_b - t_a
        if h <= 0.0:
            continue
        dr0 = p1[i] - p2[i]
        dr1 = p1[i + 1] - p2[i + 1]
        if active_accel is not None:
            d_lower = max(0.0, _chord_min_distance(dr0, dr1) - 0.125 * active_accel * (h * h))
            if d_lower > threshold_km + 1e-12:
                continue
        is_deriv = dd2[i] < 0.0 and dd2[i + 1] >= 0.0
        is_dip = (
            (i > 0 and valid[i - 1] and d2_masked[i] <= d2_masked[i - 1] and d2_masked[i] <= d2_masked[i + 1])
            or (
                i + 2 < t_grid.size
                and valid[i + 2]
                and d2_masked[i + 1] <= d2_masked[i]
                and d2_masked[i + 1] <= d2_masked[i + 2]
            )
        )
        if is_deriv or is_dip or active_accel is not None:
            brackets.append((t_a, t_b))

    refined_pts: List[Tuple[float, float, int, bool, bool]] = []
    for t_lo, t_hi in brackets:
        if not _has_budget(2):
            unresolved_intervals += 1
            break
        sub_brackets: List[Tuple[float, float]] = [(t_lo, t_hi)]
        if (t_hi - t_lo) > max(time_tolerance_seconds * 4.0, 0.5) and _has_budget(10) and subdivisions < max_subdivisions:
            full_t = np.linspace(t_lo, t_hi, 7)
            _eval_batch(full_t[1:-1])
            subdivisions += 1
            p_d2 = [_eval_point_d2(float(pt))[0] for pt in full_t]
            local_subs = [
                (float(full_t[k - 1]), float(full_t[k + 1]))
                for k in range(1, len(full_t) - 1)
                if p_d2[k] <= p_d2[k - 1] and p_d2[k] <= p_d2[k + 1]
            ]
            if local_subs:
                sub_brackets = local_subs
        for sb_lo, sb_hi in sub_brackets:
            if not _has_budget(2):
                unresolved_intervals += 1
                break
            rt, rd2, iters, conv, is_flat = _golden_section_refine(
                _eval_point_d2, sb_lo, sb_hi, time_tolerance_seconds, max_refinement_iterations, _has_budget
            )
            if not conv:
                unresolved_intervals += 1
            refined_pts.append((rt, rd2, iters, conv, is_flat))

    for bt_s in [0.0, span_sec] + extra_pts:
        d2_b, ok_b = _eval_point_d2(bt_s)
        if ok_b and math.isfinite(d2_b):
            refined_pts.append((bt_s, d2_b, 0, True, False))

    dedup_tol = max(time_tolerance_seconds * 4.0, 0.25)
    refined_pts.sort(key=lambda x: x[1])
    unique_pts: List[Tuple[float, float, int, bool, bool]] = []
    for item in refined_pts:
        if math.isfinite(item[1]) and math.sqrt(item[1]) <= threshold_km + 1e-9:
            if all(abs(item[0] - u[0]) > dedup_tol for u in unique_pts):
                unique_pts.append(item)

    unique_pts.sort(key=lambda x: x[0])
    out_results: List[ClosestApproachResult] = []
    for rt, rd2, iters, conv, is_flat in unique_pts:
        t_key = round(float(rt), 9)
        c_st = state_cache.get(t_key)
        if c_st is None or not c_st[4]:
            if _has_budget(2):
                _eval_batch(np.array([float(rt)], dtype=np.float64))
                c_st = state_cache.get(t_key)
        if c_st is None or not c_st[4]:
            unresolved_intervals += 1
            continue
        p1_f, v1_f, p2_f, v2_f, _ = c_st
        sep_km = float(np.linalg.norm(p1_f - p2_f))
        if sep_km > threshold_km + 1e-9:
            continue
        rel_speed = float(np.linalg.norm(v1_f - v2_f))
        tca_dt = normalize_utc_timestamp(t_start + timedelta(seconds=rt))
        is_bnd = rt <= time_tolerance_seconds or rt >= (span_sec - time_tolerance_seconds)
        st_enum = (
            ClosestApproachStatus.UNRESOLVED
            if not conv
            else (ClosestApproachStatus.BOUNDARY_MINIMUM if is_bnd else ClosestApproachStatus.CONVERGED)
        )
        out_results.append(
            ClosestApproachResult(
                tca_utc=tca_dt,
                tca_elapsed_seconds=rt,
                minimum_separation_km=sep_km,
                relative_speed_km_s=rel_speed,
                primary_position_gcrs_km=ImmutableCartesianPosition(
                    x_km=float(p1_f[0]), y_km=float(p1_f[1]), z_km=float(p1_f[2])
                ),
                primary_velocity_gcrs_km_s=ImmutableCartesianVelocity(
                    vx_km_s=float(v1_f[0]),
                    vy_km_s=float(v1_f[1]),
                    vz_km_s=float(v1_f[2]),
                    speed_km_s=float(np.linalg.norm(v1_f)),
                ),
                secondary_position_gcrs_km=ImmutableCartesianPosition(
                    x_km=float(p2_f[0]), y_km=float(p2_f[1]), z_km=float(p2_f[2])
                ),
                secondary_velocity_gcrs_km_s=ImmutableCartesianVelocity(
                    vx_km_s=float(v2_f[0]),
                    vy_km_s=float(v2_f[1]),
                    vz_km_s=float(v2_f[2]),
                    speed_km_s=float(np.linalg.norm(v2_f)),
                ),
                status=st_enum,
                refinement_iterations=iters,
                function_evaluations=total_evals[0],
                achieved_time_tolerance_seconds=time_tolerance_seconds if (iters > 0 and conv and not is_flat) else None,
                is_global_minimum=False,
                all_minima_count=len(unique_pts),
                refined_local_minimum_count=len(unique_pts),
                has_invalid_coverage=invalid_intervals > 0,
                has_unresolved_coverage=not conv,
            )
        )
    return tuple(out_results), unresolved_intervals, invalid_intervals, total_evals[0]


def _golden_section_refine(
    eval_d2: Callable[[float], Tuple[float, bool]],
    t_lo: float,
    t_hi: float,
    tol: float,
    max_iters: int,
    has_budget: Callable[[int], bool],
) -> Tuple[float, float, int, bool, bool]:
    if (t_hi - t_lo) <= tol:
        t_mid = 0.5 * (t_lo + t_hi)
        d2_mid, ok = eval_d2(t_mid)
        return t_mid, d2_mid, 0, ok, False

    a, b = t_lo, t_hi
    c = b - GOLDEN_RATIO * (b - a)
    d = a + GOLDEN_RATIO * (b - a)
    fc, ok_c = eval_d2(c)
    if not ok_c:
        return 0.5 * (a + b), float("inf"), 0, False, False
    fd, ok_d = eval_d2(d)
    if not ok_d:
        return c, fc, 0, False, False

    iters_done = 0
    converged = False
    for it in range(max_iters):
        if abs(b - a) <= tol:
            converged = True
            break
        if not has_budget(2):
            break
        iters_done = it + 1
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - GOLDEN_RATIO * (b - a)
            fc, ok_c = eval_d2(c)
            if not ok_c:
                break
        else:
            a = c
            c = d
            fc = fd
            d = a + GOLDEN_RATIO * (b - a)
            fd, ok_d = eval_d2(d)
            if not ok_d:
                break

    if abs(b - a) <= tol:
        converged = True

    best_t = c if fc <= fd else d
    best_d2 = min(fc, fd)
    is_flat = abs(fc - fd) <= 1e-12 * max(1.0, abs(best_d2)) and abs(b - a) > tol
    return best_t, best_d2, iters_done, converged, is_flat
