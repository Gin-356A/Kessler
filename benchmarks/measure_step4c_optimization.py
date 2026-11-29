import ctypes
import hashlib
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

os.environ.setdefault("KESSLER_OFFLINE_MODE", "1")
os.environ.setdefault("KESSLER_DEMO_REFERENCE_TIME", "2026-11-28T06:30:00Z")

from app import config
from app.models.collision import ScreeningMode
from app.models.optimization import OptimizationRequest, OptimizationSearchProfile
from app.services import collision_service, maneuver_service, optimization_service, satellite_service


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_process_rss_mb() -> float:
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        ctypes.c_ulong,
    ]
    h_proc = ctypes.windll.kernel32.GetCurrentProcess()
    if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb):
        return pmc.WorkingSetSize / (1024.0 * 1024.0)
    return 0.0


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sqlite_integrity_ok(path: str) -> str:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = conn.execute("PRAGMA integrity_check;").fetchone()
        return str(row[0]) if row else "unknown"
    finally:
        conn.close()


def main() -> None:
    db_path = config.KESSLER_CACHE_DB_PATH
    backup_path = os.path.join(os.path.dirname(db_path), "kessler_cache_backup.db")
    hash_db_before = _sha256(db_path)
    hash_bak_before = _sha256(backup_path)
    t_ref = datetime(2026, 11, 28, 6, 30, 0, tzinfo=timezone.utc)

    recs, _, _ = satellite_service.get_all_satellites()
    assert len(recs) == 592, f"Expected 592 persisted objects, got {len(recs)}"

    scr = collision_service.screen_collisions(
        mode=ScreeningMode.SATELLITES_VS_DEBRIS,
        start_time=t_ref,
        horizon_hours=72.0,
        threshold_km=50.0,
    )
    target_ev = None
    for ev in scr.events:
        if {ev.object_a.norad_cat_id, ev.object_b.norad_cat_id} == {44752, 34452}:
            target_ev = ev
            break

    assert target_ev is not None, "Required genuine conjunction 44752 vs 34452 was not found!"

    burn_start = target_ev.tca_utc - timedelta(hours=18)
    burn_end = target_ev.tca_utc - timedelta(hours=12)
    req = OptimizationRequest(
        target_norad_id=44752,
        secondary_norad_id=34452,
        conjunction_event_id=target_ev.event_id,
        burn_window_start_utc=burn_start,
        burn_window_end_utc=burn_end,
        evaluation_horizon_hours=24.0,
        min_delta_v_m_s=0.2,
        max_delta_v_m_s=5.0,
        target_separation_km=float(target_ev.minimum_separation_km) + 5.0,
        search_profile=OptimizationSearchProfile.DEFAULT,
        max_candidates=18,
        max_wall_clock_seconds=30.0,
    )

    timings = []
    res_last = None
    for run_idx in range(3):
        optimization_service.release_all_reconstructions()
        maneuver_service.clear_maneuver_cache()
        t0 = time.perf_counter()
        res = optimization_service.optimize_avoidance_maneuver(
            req,
            target_ev,
            conjunction_screening_completeness=scr.summary.completeness,
            evaluation_reference_time_utc=t_ref,
        )
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)
        res_last = res

        assert res.candidates_evaluated >= 12, f"Run {run_idx}: evaluated {res.candidates_evaluated} < 12"
        burn_times = {c.burn_time_utc for c in res.all_candidates}
        assert len(burn_times) >= 3, f"Run {run_idx}: expected >= 3 burn times, got {len(burn_times)}"
        assert any(c.delta_v.radial_m_s > 1e-6 for c in res.all_candidates)
        assert any(c.delta_v.radial_m_s < -1e-6 for c in res.all_candidates)
        assert any(c.delta_v.along_track_m_s > 1e-6 for c in res.all_candidates)
        assert any(c.delta_v.along_track_m_s < -1e-6 for c in res.all_candidates)
        assert any(c.delta_v.cross_track_m_s > 1e-6 for c in res.all_candidates)
        assert any(c.delta_v.cross_track_m_s < -1e-6 for c in res.all_candidates)
        assert any(
            abs(c.delta_v.radial_m_s) > 1e-6 and abs(c.delta_v.along_track_m_s) > 1e-6
            for c in res.all_candidates
        )
        mags = {round(c.delta_v.magnitude_m_s, 4) for c in res.all_candidates}
        assert len(mags) >= 2, f"Run {run_idx}: expected multiple magnitudes, got {mags}"
        assert all(c.not_yet_secondary_screened is True for c in res.all_candidates)
        assert maneuver_service.get_resource_stats()["retained_solution_refs"] == 0
        assert maneuver_service.get_resource_stats()["temporary_reserved_bytes"] == 0

    assert res_last is not None
    optimization_service.release_all_reconstructions()
    timings_sorted = sorted(timings)
    median_s = timings_sorted[1]
    worst_s = timings_sorted[-1]

    hash_db_after = _sha256(db_path)
    hash_bak_after = _sha256(backup_path)
    db_integrity = _sqlite_integrity_ok(db_path)
    bak_integrity = _sqlite_integrity_ok(backup_path)

    print(f"Objects: {len(recs)}")
    print(
        f"Genuine conjunction: 44752 vs 34452 | orig_tca={target_ev.tca_utc.isoformat()} | orig_sep={target_ev.minimum_separation_km:.6f} km"
    )
    if res_last.nominal_reference is not None:
        nom_ca = res_last.nominal_reference.baseline_closest_approach
        print(
            f"Canonical nominal: sep={nom_ca.minimum_separation_km:.6f} km | tca={nom_ca.tca_utc.isoformat()} | "
            f"suitability={res_last.nominal_reference.baseline_suitability_status.value} | "
            f"cross_burn_pos={res_last.nominal_reference.cross_burn_max_position_disagreement_km:.6f} km | "
            f"cross_burn_sep={res_last.nominal_reference.cross_burn_max_separation_disagreement_km:.6f} km | "
            f"cross_burn_tca={res_last.nominal_reference.cross_burn_max_tca_disagreement_seconds:.6f} s"
        )
    print(
        f"Optimization status: {res_last.status.value} | evaluated={res_last.candidates_evaluated} | "
        f"suitable={res_last.candidates_suitable} | pareto={res_last.candidates_pareto_optimal} | "
        f"omitted={res_last.omitted_dimensions}"
    )
    print(
        f"Work counters: dyn={res_last.numerical_dynamics_evaluations}, ca={res_last.closest_approach_evaluations}, "
        f"base_assess={res_last.baseline_and_assessment_evaluations}, "
        f"cached_sec={res_last.cached_secondary_evaluations}, fresh_sec={res_last.fresh_secondary_evaluations}"
    )
    if res_last.selected_min_dv is not None:
        print(
            f"Min-dV suitable: {res_last.selected_min_dv.delta_v.magnitude_m_s:.3f} m/s -> "
            f"{res_last.selected_min_dv.post_maneuver_closest_approach.minimum_separation_km:.6f} km"
        )
    if res_last.selected_max_separation is not None:
        print(
            f"Max-sep suitable: {res_last.selected_max_separation.delta_v.magnitude_m_s:.3f} m/s -> "
            f"{res_last.selected_max_separation.post_maneuver_closest_approach.minimum_separation_km:.6f} km"
        )
    for c in res_last.all_candidates[:5]:
        print(
            f"  Sample cand {c.candidate_id}: bt={c.burn_time_utc.isoformat()} dv={c.delta_v.magnitude_m_s:.3f} m/s "
            f"sep={c.post_maneuver_closest_approach.minimum_separation_km} "
            f"p4b={c.suitability_status.value} p4c={c.candidate_status.value}"
        )
    print(
        f"Timings (s): {[round(x, 3) for x in timings]}, median={median_s:.3f}s, worst={worst_s:.3f}s (target <= 30.0s)"
    )
    print(
        f"Peak engine-owned bytes: {res_last.peak_engine_owned_bytes} | Process RSS: {_get_process_rss_mb():.2f} MB"
    )
    print(f"Resource stats after cleanup: {maneuver_service.get_resource_stats()}")
    print(f"Evidence stats after cleanup: {collision_service.get_trusted_evidence_stats()}")
    print(f"DB SHA-256 : {hash_db_before} -> {hash_db_after} (integrity={db_integrity})")
    print(f"BAK SHA-256: {hash_bak_before} -> {hash_bak_after} (integrity={bak_integrity})")

    assert hash_db_before == hash_db_after and db_integrity == "ok"
    assert hash_bak_before == hash_bak_after and bak_integrity == "ok"
    assert median_s <= 30.0, f"Median {median_s:.3f}s exceeded 30.0s target!"


if __name__ == "__main__":
    main()
