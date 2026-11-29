import ctypes
import ctypes.wintypes
import hashlib
import json
import math
import os
import platform
import sqlite3
import statistics
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import scipy
import skyfield

sys.path.insert(0, r"E:\Kessler\backend")
os.environ["KESSLER_OFFLINE_MODE"] = "1"
os.environ["KESSLER_DEMO_REFERENCE_TIME"] = "2026-11-28T06:30:00Z"

from app import config
from app.models.collision import ScreeningMode
from app.models.maneuver import DynamicsModelType, ManeuverDeltaVInput
from app.services import collision_service, maneuver_dynamics, maneuver_service, satellite_service
from app.services.orbit_service import InvalidParametersError


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.wintypes.DWORD),
        ("dwMemoryLoad", ctypes.wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


k32 = ctypes.windll.kernel32
k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
k32.K32GetProcessMemoryInfo.argtypes = [
    ctypes.wintypes.HANDLE,
    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
    ctypes.wintypes.DWORD,
]
k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
k32.GlobalMemoryStatusEx.restype = ctypes.wintypes.BOOL


def get_rss_mb() -> tuple[float, float]:
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / (1024 * 1024), pmc.PeakWorkingSetSize / (1024 * 1024)


def get_system_memory_mb() -> tuple[float, float]:
    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(ms)
    k32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return ms.ullTotalPhys / (1024 * 1024), ms.ullAvailPhys / (1024 * 1024)


def solve_kepler(a_km: float, ecc: float, inc_deg: float) -> tuple[np.ndarray, np.ndarray]:
    mu = maneuver_dynamics.MU_EARTH_KM3_S2
    r_p = a_km * (1.0 - ecc)
    v_p = math.sqrt(mu * (1.0 + ecc) / r_p)
    inc = math.radians(inc_deg)
    return np.array([r_p, 0.0, 0.0]), np.array([0.0, v_p * math.cos(inc), v_p * math.sin(inc)])


def _angle_rad(k0: np.ndarray, k1: np.ndarray) -> float:
    return math.atan2(float(np.linalg.norm(np.cross(k0, k1))), float(np.dot(k0, k1)))


def main() -> None:
    satellite_service.load_persisted_cache()
    ref_time = datetime(2026, 11, 28, 6, 30, 0, tzinfo=timezone.utc)
    rss_start, _ = get_rss_mb()
    tot_phys_mb, avail_phys_mb = get_system_memory_mb()

    ctx_base_meta, _ = maneuver_service.build_simulation_context(25544, ref_time, horizon_hours=1.0)
    reproducibility = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "skyfield_version": skyfield.__version__,
        "cpu": platform.processor(),
        "total_system_memory_mb": round(tot_phys_mb, 2),
        "available_system_memory_mb": round(avail_phys_mb, 2),
        "algorithm_version": maneuver_service.MANEUVER_ALGORITHM_VERSION,
        "dataset_id": ctx_base_meta.dataset_id,
        "reference_timestamp_utc": ref_time.isoformat(),
        "solver_settings": ctx_base_meta.solver_settings.model_dump(mode="json"),
        "resource_limits": {
            "max_concurrent_integrations": config.MANEUVER_MAX_CONCURRENT_INTEGRATIONS,
            "max_queued_integrations": config.MANEUVER_MAX_QUEUED_INTEGRATIONS,
            "max_single_flight_waiters": config.MANEUVER_MAX_SINGLE_FLIGHT_WAITERS,
            "engine_memory_budget_mb": config.MANEUVER_ENGINE_MEMORY_BUDGET_MB,
            "baseline_cache_max_size": config.MANEUVER_BASELINE_CACHE_MAX_SIZE,
            "baseline_cache_max_memory_mb": config.MANEUVER_BASELINE_CACHE_MAX_MEMORY_MB,
        },
        "benchmark_repetitions": 5,
    }

    axis_results = {}
    k0 = maneuver_dynamics.compute_earth_symmetry_axis_gcrs(ref_time)
    for h in (1.0, 6.0, 24.0, 72.0):
        grid_step_sec = 60.0
        n_pts = int((h * 3600.0) / grid_step_sec) + 1
        max_ang = 0.0
        end_ang = 0.0
        for idx in range(n_pts):
            k_cur = maneuver_dynamics.compute_earth_symmetry_axis_gcrs(ref_time + timedelta(seconds=idx * grid_step_sec))
            ang = _angle_rad(k0, k_cur)
            if ang > max_ang:
                max_ang = ang
            if idx == n_pts - 1:
                end_ang = ang
        axis_results[f"{int(h)}h"] = {
            "reference_epoch_utc": ref_time.isoformat(),
            "duration_hours": h,
            "sampling_resolution_seconds": grid_step_sec,
            "endpoint_ang_rad": end_ang,
            "endpoint_ang_arcsec": end_ang * 206264.806,
            "max_observed_ang_rad": max_ang,
            "max_observed_ang_arcsec": max_ang * 206264.806,
        }

    regime_diffs = []
    for name, a_km, ecc, inc_deg in [
        ("LEO_400_51.6", 6778.137, 0.001, 51.6),
        ("LEO_800_SSO", 7178.137, 0.01, 97.4),
        ("MEO_2000_28.5", 8378.137, 0.05, 28.5),
        ("GEO_0.0", 42164.0, 0.0, 0.5),
        ("HEO_e0.2", 10000.0, 0.2, 63.4),
    ]:
        r0, v0 = solve_kepler(a_km, ecc, inc_deg)
        dur = 259200.0
        sf_0 = maneuver_dynamics.integrate_orbit_dop853(ref_time, r0, v0, dur, DynamicsModelType.CENTRAL_PLUS_J2, k0)
        stv_0 = maneuver_dynamics.integrate_orbit_time_varying_k(ref_time, r0, v0, dur)
        dv_km_s = np.array([0.0, 0.0005, 0.0], dtype=np.float64)
        sf_m = maneuver_dynamics.integrate_orbit_dop853(ref_time, r0, v0 + dv_km_s, dur, DynamicsModelType.CENTRAL_PLUS_J2, k0)
        stv_m = maneuver_dynamics.integrate_orbit_time_varying_k(ref_time, r0, v0 + dv_km_s, dur)
        tg = np.linspace(0.0, dur, 200)
        pf, vf = sf_0.evaluate_elapsed(tg)
        ptv, vtv = stv_0.evaluate_elapsed(tg)
        pfm, _ = sf_m.evaluate_elapsed(tg)
        ptvm, _ = stv_m.evaluate_elapsed(tg)
        dp = np.linalg.norm(pf - ptv, axis=1) * 1000.0
        dv = np.linalg.norm(vf - vtv, axis=1) * 1000.0
        disp_f = np.linalg.norm(pfm - pf, axis=1) * 1000.0
        disp_tv = np.linalg.norm(ptvm - ptv, axis=1) * 1000.0
        ddisp = np.abs(disp_f - disp_tv)
        regime_diffs.append({
            "regime": name,
            "max_pos_m": round(float(np.max(dp)), 4),
            "rms_pos_m": round(float(np.sqrt(np.mean(dp ** 2))), 4),
            "final_pos_m": round(float(dp[-1]), 4),
            "max_vel_m_s": round(float(np.max(dv)), 6),
            "rms_vel_m_s": round(float(np.sqrt(np.mean(dv ** 2))), 6),
            "final_vel_m_s": round(float(dv[-1]), 6),
            "max_diff_disp_m": round(float(np.max(ddisp)), 4),
        })

    horizons = {}
    targets_ms = {1.0: 100.0, 6.0: 500.0, 24.0: 2000.0, 72.0: 6000.0}
    for h in (1.0, 6.0, 24.0, 72.0):
        cold_times, lw_reused_times, conv_times, full_reused_times = [], [], [], []
        ctx_h, _ = maneuver_service.build_simulation_context(25544, ref_time, horizon_hours=h)
        dv_same = ManeuverDeltaVInput(along_track_m_s=1.0)
        lw_warm = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_h, dv_same)
        maneuver_service.to_full_simulation_result(lw_warm, output_step_seconds=60)
        if lw_warm.trajectory_handle is not None:
            lw_warm.trajectory_handle.release()

        for _ in range(5):
            maneuver_service.clear_maneuver_cache()
            t0 = time.perf_counter()
            lw_c = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_h, dv_same)
            cold_times.append((time.perf_counter() - t0) * 1000.0)
            if lw_c.trajectory_handle is not None:
                lw_c.trajectory_handle.release()

            t1 = time.perf_counter()
            lw_r = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_h, dv_same)
            t2 = time.perf_counter()
            full_r = maneuver_service.to_full_simulation_result(lw_r, output_step_seconds=60)
            t3 = time.perf_counter()
            lw_reused_times.append((t2 - t1) * 1000.0)
            conv_times.append((t3 - t2) * 1000.0)
            full_reused_times.append((t3 - t1) * 1000.0)
            if lw_r.trajectory_handle is not None:
                lw_r.trajectory_handle.release()

        horizons[f"{int(h)}h"] = {
            "target_reused_median_ms": targets_ms[h],
            "cold_lw_median_ms": round(statistics.median(cold_times), 2),
            "reused_lw_median_ms": round(statistics.median(lw_reused_times), 2),
            "reused_lw_worst_ms": round(max(lw_reused_times), 2),
            "reused_lw_stdev_ms": round(statistics.stdev(lw_reused_times), 2),
            "to_full_conversion_median_ms": round(statistics.median(conv_times), 2),
            "reused_full_median_ms": round(statistics.median(full_reused_times), 2),
            "reused_full_worst_ms": round(max(full_reused_times), 2),
            "gate_lw_pass": statistics.median(lw_reused_times) <= targets_ms[h],
            "gate_full_pass": statistics.median(full_reused_times) <= targets_ms[h],
            "base_evals": full_r.baseline_solver_evaluations,
            "man_evals": full_r.maneuvered_solver_evaluations,
        }

    maneuver_service.clear_maneuver_cache()
    ctx24, _ = maneuver_service.build_simulation_context(25544, ref_time, horizon_hours=24.0)
    tracemalloc.start()
    lw24 = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx24, ManeuverDeltaVInput(along_track_m_s=0.5))
    _, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if lw24.trajectory_handle is not None:
        lw24.trajectory_handle.release()

    maneuver_service.clear_maneuver_cache()
    maneuver_service.reset_concurrency_stats()
    conc_ctxs = [
        maneuver_service.build_simulation_context(25544, ref_time + timedelta(seconds=k * 5), horizon_hours=24.0)[0]
        for k in range(4)
    ]
    t_conc0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        f_equiv = [pool.submit(maneuver_service.simulate_impulsive_maneuver_lightweight, conc_ctxs[0], ManeuverDeltaVInput()) for _ in range(3)]
        f_dist = [pool.submit(maneuver_service.simulate_impulsive_maneuver_lightweight, c, ManeuverDeltaVInput(along_track_m_s=0.5)) for c in conc_ctxs[1:]]
        conc_results = [f.result(timeout=60.0) for f in (f_equiv + f_dist)]
    conc_elapsed_ms = (time.perf_counter() - t_conc0) * 1000.0
    conc_stats = maneuver_service.get_concurrency_stats()
    for r in conc_results:
        if r.trajectory_handle is not None:
            r.trajectory_handle.release()
    res_stats_after_conc = maneuver_service.get_resource_stats()

    res_sd72 = collision_service.screen_collisions(mode=ScreeningMode.SATELLITES_VS_DEBRIS, start_time=ref_time, horizon_hours=72.0, threshold_km=50.0, limit=1000)
    matches_44752 = [e for e in res_sd72.events if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {34452, 44752}]
    if matches_44752:
        ev_demo = matches_44752[0]
        demo_target_id = 44752
        requested_pair_present = True
    else:
        ev_demo = [
            e for e in res_sd72.events
            if (ref_time + timedelta(hours=14)) <= e.tca_utc <= (ref_time + timedelta(hours=58))
        ][0]
        demo_target_id = (
            ev_demo.object_a.norad_cat_id
            if ev_demo.object_a.category.value != "debris"
            else ev_demo.object_b.norad_cat_id
        )
        requested_pair_present = False
    ctx_demo, _ = maneuver_service.build_simulation_context(
        demo_target_id, ref_time + timedelta(hours=12.0), horizon_hours=48.0,
        evaluation_reference_time_utc=ref_time, conjunction=ev_demo,
        conjunction_screening_completeness=res_sd72.summary.completeness,
        post_tca_observation_hours=2.0,
    )
    demo_out = {}
    for label, dv in [
        ("zero", ManeuverDeltaVInput()),
        ("radial_0.5", ManeuverDeltaVInput(radial_m_s=0.5)),
        ("along_track_0.5", ManeuverDeltaVInput(along_track_m_s=0.5)),
        ("cross_track_0.5", ManeuverDeltaVInput(cross_track_m_s=0.5)),
        ("combined_0.5", ManeuverDeltaVInput(radial_m_s=0.2, along_track_m_s=0.4, cross_track_m_s=0.2)),
    ]:
        t_d0 = time.perf_counter()
        lw = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_demo, dv)
        d_ms = (time.perf_counter() - t_d0) * 1000.0
        demo_out[label] = {
            "lw_ms": round(d_ms, 2),
            "tca_disp_km": round(lw.maneuver_induced_deviations.tca_position_diff_km, 6) if lw.maneuver_induced_deviations and lw.maneuver_induced_deviations.tca_position_diff_km is not None else None,
            "max_disp_km": round(lw.maneuver_induced_deviations.max_position_diff_km, 6) if lw.maneuver_induced_deviations else None,
            "sgp4_tca_disagree_km": round(lw.model_disagreement.metrics.tca_position_diff_km, 4) if lw.model_disagreement.metrics and lw.model_disagreement.metrics.tca_position_diff_km is not None else None,
            "sgp4_max_disagree_km": round(lw.model_disagreement.metrics.max_position_diff_km, 4) if lw.model_disagreement.metrics else None,
            "disagree_status": lw.model_disagreement.status.value,
            "suitability": lw.suitability_status.value,
            "diag_passed": lw.numerical_diagnostics.diagnostics_passed,
            "zero_dv_ok": lw.numerical_diagnostics.zero_dv_equivalence_verified,
            "domain_status": lw.numerical_diagnostics.continuous_domain_status.value,
        }
        if lw.trajectory_handle is not None:
            lw.trajectory_handle.release()
    maneuver_service.release_simulation_context(ctx_demo)

    debris_rejected = False
    try:
        maneuver_service.build_simulation_context(33761, ref_time, horizon_hours=24.0)
    except InvalidParametersError:
        debris_rejected = True

    rss_end, peak_rss = get_rss_mb()
    collision_service.shutdown_collision_executor()

    db_hashes = {}
    for fn in ("kessler_cache.db", "kessler_cache_backup.db"):
        p = os.path.join(r"E:\Kessler\backend\data", fn)
        with open(p, "rb") as f:
            h_val = hashlib.sha256(f.read()).hexdigest()
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        chk = conn.execute("PRAGMA integrity_check;").fetchone()[0]
        conn.close()
        db_hashes[fn] = {"sha256": h_val, "integrity": chk, "bytes": os.path.getsize(p)}

    print(json.dumps({
        "reproducibility": reproducibility,
        "axis_drift": axis_results,
        "regime_fixed_vs_time_varying_72h": regime_diffs,
        "iss_horizons": horizons,
        "concurrent_workload_24h": {
            "elapsed_ms": round(conc_elapsed_ms, 2),
            "concurrency_stats": conc_stats,
            "resource_stats_after_release": res_stats_after_conc,
        },
        "traced_peak_24h_mb": round(peak_traced / (1024 * 1024), 2),
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        "peak_rss_mb": round(peak_rss, 2),
        "demo_conjunction_meta": {
            "requested_44752_vs_34452_present": requested_pair_present,
            "persisted_total_objects": res_sd72.summary.available_objects,
            "event_id": ev_demo.event_id,
            "target_norad_id": demo_target_id,
            "object_a_norad_id": ev_demo.object_a.norad_cat_id,
            "object_b_norad_id": ev_demo.object_b.norad_cat_id,
            "tca_utc": ev_demo.tca_utc.isoformat(),
            "minimum_separation_km": round(ev_demo.minimum_separation_km, 6),
        },
        "demo_conjunction_results": demo_out,
        "debris_33761_rejected": debris_rejected,
        "db_integrity": db_hashes,
    }, indent=2))


if __name__ == "__main__":
    main()
