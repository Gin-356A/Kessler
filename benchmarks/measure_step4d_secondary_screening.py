import ctypes
import hashlib
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

os.environ.setdefault("KESSLER_OFFLINE_MODE", "1")
os.environ.setdefault("KESSLER_DEMO_REFERENCE_TIME", "2026-11-28T06:30:00Z")

from app import config
from app.models.collision import ScreeningMode
from app.models.maneuver import ManeuverDeltaVInput
from app.models.optimization import (
    FinalistReconstructionRecord,
    OptimizationRequest,
    OptimizationSearchProfile,
)
from app.models.orbit import BatchPropagationResult
from app.models.secondary_screening import (
    FinalManeuverAssessmentRequest,
    SecondaryScreeningRequest,
)
from app.services import (
    collision_service,
    maneuver_service,
    optimization_service,
    orbit_service,
    satellite_service,
    secondary_screening_service,
)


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
        return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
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


def _build_diagnostic_finalist(target_ev, t_ref: datetime) -> FinalistReconstructionRecord:
    burn_t = target_ev.tca_utc - timedelta(hours=22)
    hor_h = 24.0
    ctx, _ = maneuver_service.build_simulation_context(
        target_norad_id=44752,
        maneuver_time_utc=burn_t,
        horizon_hours=hor_h,
        evaluation_reference_time_utc=t_ref,
        conjunction=target_ev,
    )
    snap_lease_id = None
    try:
        lw = maneuver_service.simulate_impulsive_maneuver_lightweight(
            ctx, ManeuverDeltaVInput(along_track_m_s=1.0)
        )
        try:
            recs_all, _, _ = satellite_service.get_all_satellites()
            rec_by_cat, w_by_cat, o_by_cat, off_m, _ = satellite_service.capture_dataset_snapshot_with_token()
            miss_c = any(not rec_by_cat.get(c) for c in satellite_service.SatelliteCategory)
            snap_lease_id = collision_service.register_catalog_snapshot(
                ctx.dataset_id,
                ctx.dataset_metadata_digest,
                recs_all,
                satellite_service.DataSourceStatus.PERSISTED,
                miss_c,
                off_m,
                [],
            )
            assert ctx.secondary_record_snapshot is not None
            assert lw.trajectory_handle is not None
            from app.services.closest_approach import find_closest_approach

            sec_rec = maneuver_service._frozen_snapshot_to_record(ctx.secondary_record_snapshot)
            ca = find_closest_approach(
                primary_eval=lw.trajectory_handle.evaluate_maneuvered_batch,
                secondary_eval_with_mask=lambda ts: (
                    orbit_service.propagate_batch([sec_rec], ts).positions_km[0],
                    orbit_service.propagate_batch([sec_rec], ts).velocities_km_s[0],
                    orbit_service.propagate_batch([sec_rec], ts).validity_mask[0],
                ),
                window_start_utc=ctx.simulation_start_utc,
                window_end_utc=ctx.simulation_end_utc,
                heuristic_accel_bound_km_s2=config.SECONDARY_HEURISTIC_ACCEL_BOUND_KM_S2,
            )
            bound_target = max(5.0, float(ctx.conjunction_original_separation_km or 0.0) + 1.0)
            rec = FinalistReconstructionRecord(
                reconstruction_id="diag44752recon01",
                candidate_id="diag44752c01",
                dataset_id=ctx.dataset_id,
                dataset_metadata_digest=ctx.dataset_metadata_digest,
                dataset_token_digest=ctx.dataset_token_digest,
                target_record_snapshot=ctx.target_record_snapshot,
                secondary_record_snapshot=ctx.secondary_record_snapshot,
                conjunction_event_id=ctx.conjunction_event_id,
                conjunction_evidence_id=ctx.conjunction_evidence_id,
                conjunction_original_tca_utc=ctx.conjunction_original_tca_utc,
                conjunction_original_separation_km=ctx.conjunction_original_separation_km,
                conjunction_post_tca_observation_hours=ctx.conjunction_post_tca_observation_hours,
                conjunction_refinement_status=ctx.conjunction_refinement_status,
                conjunction_screening_completeness=ctx.conjunction_screening_completeness,
                evaluation_reference_time_utc=ctx.evaluation_reference_time_utc,
                burn_time_utc=burn_t,
                observation_start_utc=ctx.simulation_start_utc,
                observation_end_utc=ctx.simulation_end_utc,
                canonical_observation_start_utc=ctx.simulation_start_utc,
                canonical_observation_end_utc=ctx.simulation_end_utc,
                canonical_initial_state=ctx.initial_pre_maneuver_state,
                canonical_dynamics=ctx.dynamics,
                canonical_solver_settings=ctx.solver_settings,
                bound_target_separation_km=bound_target,
                initial_pre_maneuver_state=ctx.initial_pre_maneuver_state,
                delta_v=lw.delta_v,
                dynamics=ctx.dynamics,
                solver_settings=ctx.solver_settings,
                reliability_config=ctx.reliability_config,
                simulation_id=lw.simulation_id,
                maneuver_algorithm_version=maneuver_service.MANEUVER_ALGORITHM_VERSION,
                optimization_algorithm_version=optimization_service.OPTIMIZATION_ALGORITHM_VERSION,
                post_maneuver_closest_approach=ca,
                model_disagreement=lw.model_disagreement,
                numerical_diagnostics=lw.numerical_diagnostics,
                suitability_status=lw.suitability_status,
                candidate_status=optimization_service.CandidateStatus.REQUIRES_ADDITIONAL_VALIDATION,
                not_yet_secondary_screened=True,
                expires_at_utc=datetime.now(timezone.utc) + timedelta(hours=1),
            )
            optimization_service._register_finalist_reconstruction(rec)
            return rec
        finally:
            if lw.trajectory_handle is not None:
                lw.trajectory_handle.release()
    finally:
        if snap_lease_id is not None:
            collision_service.release_catalog_snapshot_lease(snap_lease_id)
        maneuver_service.release_simulation_context(ctx)


def _setup_24h_workload_c_encounter(base_t: datetime):
    from tests.test_satellites import DEBRIS_CSV, OMM_CSV_HEADER, STARLINK_CSV

    low_drag_target_csv = (
        OMM_CSV_HEADER
        + "SENTINEL-BENCH,2020-001A,2024-06-15T12:00:00.000000,"
        "14.20000000,0.0005000,98.6000,290.1234,123.4567,200.9876,"
        "0,U,25544,999,45678,0,0,0\n"
    )

    def _mock_fetch(url: str) -> str:
        if "CATNR=25544" in url:
            return low_drag_target_csv
        if "GROUP=starlink" in url:
            return STARLINK_CSV
        if "GROUP=cosmos-2251-debris" in url or "NAME=COSMOS" in url:
            return DEBRIS_CSV
        return ""

    with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch):
        recs_all = sorted(
            satellite_service.get_all_satellites()[0],
            key=lambda r: (r.norad_cat_id, r.category.value),
        )

    target_rec = [r for r in recs_all if r.norad_cat_id == 25544][0]
    tca_dt = base_t + timedelta(hours=2)
    orig_prop = orbit_service.propagate_batch
    tgt_at_tca = orig_prop([target_rec], [tca_dt])
    p_tgt_tca = tgt_at_tca.positions_km[0, 0]
    v_tgt_tca = tgt_at_tca.velocities_km_s[0, 0]

    t_sec_tca = base_t + timedelta(hours=3)
    tgt_at_3h = orig_prop([target_rec], [t_sec_tca])
    p_3h = tgt_at_3h.positions_km[0, 0]
    v_3h = tgt_at_3h.velocities_km_s[0, 0]

    def patched_prop(records, timestamps):
        if len(records) == 1 and records[0].norad_cat_id == 25544:
            return orig_prop(records, timestamps)
        n_r = len(records)
        n_t = len(timestamps)
        pos = np.zeros((n_r, n_t, 3), dtype=np.float64)
        vel = np.zeros((n_r, n_t, 3), dtype=np.float64)
        mask = np.ones((n_r, n_t), dtype=bool)
        r_hat = p_tgt_tca / np.linalg.norm(p_tgt_tca)
        r_hat2 = p_3h / np.linalg.norm(p_3h)
        for ri, rec in enumerate(records):
            if rec.norad_cat_id == 25544:
                tgt_res = orig_prop([target_rec], timestamps)
                pos[ri] = tgt_res.positions_km[0]
                vel[ri] = tgt_res.velocities_km_s[0]
                mask[ri] = tgt_res.validity_mask[0]
            elif rec.norad_cat_id == 34454:
                v_sec = -v_tgt_tca
                for ti, dt in enumerate(timestamps):
                    dt_s = (dt - tca_dt).total_seconds()
                    pos[ri, ti] = p_tgt_tca + 1.0 * r_hat + dt_s * v_sec
                    vel[ri, ti] = v_sec
            elif rec.norad_cat_id == 44713:
                for ti, dt in enumerate(timestamps):
                    dt_s = (dt - t_sec_tca).total_seconds()
                    pos[ri, ti] = p_3h + 20.0 * r_hat2 + dt_s * (-v_3h)
                    vel[ri, ti] = -v_3h
            else:
                for ti in range(n_t):
                    pos[ri, ti] = np.array([25000.0 + rec.norad_cat_id, 0.0, 0.0])
                    vel[ri, ti] = np.array([0.0, 3.0, 0.0])
        return BatchPropagationResult(
            norad_ids=[r.norad_cat_id for r in records],
            object_names=[r.object_name for r in records],
            categories=[r.category for r in records],
            timestamps_utc=list(timestamps),
            positions_km=pos,
            velocities_km_s=vel,
            validity_mask=mask,
            warnings=[],
        )

    def conj_eval(obj_idx, timestamps):
        rec = recs_all[obj_idx]
        b = patched_prop([rec], timestamps)
        return b.positions_km[0], b.velocities_km_s[0], b.validity_mask[0]

    scr = collision_service.screen_collisions(
        mode=ScreeningMode.SATELLITES_VS_DEBRIS,
        start_time=base_t,
        horizon_hours=4.0,
        threshold_km=50.0,
        evaluator=conj_eval,
    )
    ev = [e for e in scr.events if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {25544, 34454}][0]
    return scr, ev, patched_prop


def _run_workload_c() -> tuple[list[float], object]:
    timings_c = []
    res_c = None
    tmp_dir = tempfile.mkdtemp()
    base_t = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    try:
        with (
            patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", os.path.join(tmp_dir, "wc.db")),
            patch.object(satellite_service, "KESSLER_OFFLINE_MODE", False),
            patch.object(orbit_service, "KESSLER_DEMO_REFERENCE_TIME", base_t),
        ):
            satellite_service.reset_cache()
            collision_service.clear_collision_cache()
            scr, ev, patched_prop = _setup_24h_workload_c_encounter(base_t)
            req = FinalManeuverAssessmentRequest(
                conjunction_event_id=ev.event_id,
                target_norad_id=25544,
                secondary_norad_id=34454,
                burn_window_start_utc=base_t,
                burn_window_end_utc=base_t + timedelta(minutes=20),
                evaluation_horizon_hours=24.0,
                min_delta_v_m_s=1.0,
                max_delta_v_m_s=5.0,
                target_separation_km=3.0,
                secondary_threshold_km=25.0,
                min_secondary_separation_km=22.0,
                max_candidates=12,
                max_finalists_to_screen=3,
            )
            with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
                for _ in range(3):
                    secondary_screening_service.clear_secondary_screening_cache()
                    maneuver_service.clear_maneuver_cache()
                    t0 = time.perf_counter()
                    res_c = secondary_screening_service.assess_maneuver_end_to_end(
                        req,
                        conjunction=ev,
                        screening_completeness=scr.summary.completeness,
                        evaluation_reference_time_utc=base_t,
                        stop_on_first_acceptable=False,
                    )
                    timings_c.append(time.perf_counter() - t0)
                    print(
                        f"Workload C rep: elapsed={timings_c[-1]:.3f}s opt_status={res_c.optimization_status.value} "
                        f"eval={res_c.candidates_evaluated} suitable={res_c.candidates_suitable} "
                        f"outcomes={len(res_c.evaluated_finalist_outcomes)} unprocessed={res_c.unprocessed_finalists_count} "
                        f"comp={res_c.assessment_completeness} final_status={res_c.final_status.value} "
                        f"reasons={res_c.reason_codes}"
                    )
                    for oi, out in enumerate(res_c.evaluated_finalist_outcomes):
                        obs_h = (out.observation_end_utc - out.observation_start_utc).total_seconds() / 3600.0
                        print(
                            f"  C outcome[{oi}]: cand={out.candidate_id} dv={out.delta_v.magnitude_m_s:.4f} "
                            f"obs_h={obs_h:.2f}h status={out.final_status.value} comp={out.completeness.value} reasons={out.reason_codes}"
                        )
                    assert res_c.candidates_evaluated >= 12
                    assert len(res_c.evaluated_finalist_outcomes) == 3
                    assert len({o.candidate_id for o in res_c.evaluated_finalist_outcomes}) == 3
                    assert all(o.completeness.value == "complete" for o in res_c.evaluated_finalist_outcomes)
                    assert all(
                        (o.observation_end_utc - o.observation_start_utc).total_seconds() >= 86400.0 - 1.0
                        for o in res_c.evaluated_finalist_outcomes
                    )
    finally:
        optimization_service.release_all_reconstructions()
        secondary_screening_service.release_all_public_results()
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        maneuver_service.clear_maneuver_cache()
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return timings_c, res_c


def main() -> None:
    workload_c_only = "--workload-c-only" in sys.argv[1:]
    db_path = config.KESSLER_CACHE_DB_PATH
    backup_path = os.path.join(os.path.dirname(db_path), "kessler_cache_backup.db")
    hash_db_before = _sha256(db_path)
    hash_bak_before = _sha256(backup_path)
    t_ref = datetime(2026, 11, 28, 6, 30, 0, tzinfo=timezone.utc)

    secondary_screening_service.ensure_secondary_screening_ready()
    collision_service.ensure_collision_executor()

    workload_a_times = []
    workload_b_times = []
    res_a = None
    res_b = None
    res_50km = None
    if not workload_c_only:
        try:
            recs, _, _ = satellite_service.get_all_satellites()
            assert len(recs) == 592

            scr = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=t_ref,
                horizon_hours=72.0,
                threshold_km=50.0,
            )
            target_ev = [e for e in scr.events if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {44752, 34452}][0]
            f_rec = _build_diagnostic_finalist(target_ev, t_ref)

            for _ in range(3):
                secondary_screening_service.clear_secondary_screening_cache()
                t0 = time.perf_counter()
                res_a = secondary_screening_service.screen_finalist_secondary_conjunctions(
                    SecondaryScreeningRequest(
                        finalist_ref_id=f_rec.reconstruction_id,
                        screening_horizon_hours=24.0,
                        secondary_threshold_km=15.0,
                        min_secondary_separation_km=5.0,
                        diagnostic_mode=True,
                    )
                )
                workload_a_times.append(time.perf_counter() - t0)
                assert res_a.coverage.objects_considered == 592
                assert res_a.coverage.eligible_objects == 591
                assert res_a.secondary_threshold_km == 15.0
                assert (res_a.observation_end_utc - res_a.observation_start_utc).total_seconds() >= 86400.0 - 1.0
                assert res_a.final_status.value == "requires_additional_validation"

            for _ in range(3):
                t0 = time.perf_counter()
                res_b = secondary_screening_service.screen_finalist_secondary_conjunctions(
                    SecondaryScreeningRequest(
                        finalist_ref_id=f_rec.reconstruction_id,
                        screening_horizon_hours=24.0,
                        secondary_threshold_km=15.0,
                        min_secondary_separation_km=5.0,
                        diagnostic_mode=True,
                    )
                )
                workload_b_times.append(time.perf_counter() - t0)
                assert res_b.coverage.served_from_cache is True
                assert res_b.finalist_ref_id == f_rec.reconstruction_id

            res_50km = secondary_screening_service.screen_finalist_secondary_conjunctions(
                SecondaryScreeningRequest(
                    finalist_ref_id=f_rec.reconstruction_id,
                    screening_horizon_hours=24.0,
                    secondary_threshold_km=50.0,
                    min_secondary_separation_km=5.0,
                    diagnostic_mode=True,
                )
            )
        finally:
            optimization_service.release_all_reconstructions()
            secondary_screening_service.release_all_public_results()
            collision_service.clear_collision_cache()
            maneuver_service.clear_maneuver_cache()
            satellite_service.reset_cache()

    workload_c_times, res_c = _run_workload_c()

    med_c = sorted(workload_c_times)[1]
    hash_db_after = _sha256(db_path)
    hash_bak_after = _sha256(backup_path)
    db_integrity = _sqlite_integrity_ok(db_path)
    bak_integrity = _sqlite_integrity_ok(backup_path)
    res_stats = maneuver_service.get_resource_stats()
    ev_stats = collision_service.get_trusted_evidence_stats()
    snap_stats = collision_service.get_catalog_snapshot_stats()

    if not workload_c_only:
        med_a = sorted(workload_a_times)[1]
        med_b_ms = sorted(workload_b_times)[1] * 1000.0
        print(f"Workload A (592-obj 24h 15km diagnostic) timings (s): {[round(x, 3) for x in workload_a_times]}, median={med_a:.3f}s (target <= 15.0s)")
        print(f"Workload A coverage: eligible={res_a.coverage.eligible_objects}, fully_assessed={res_a.coverage.fully_assessed_objects}, heur_excl={res_a.coverage.heuristic_exclusions}, status={res_a.final_status.value}")
        print(f"Workload B (cached 24h) timings (ms): {[round(x*1000, 3) for x in workload_b_times]}, median={med_b_ms:.3f}ms (target <= 100.0ms)")
        print(f"50km diagnostic encounters: {res_50km.total_secondary_encounters_detected} (returned={len(res_50km.secondary_encounters)})")

    print(f"Workload C (24h opt >=12 + 3 finalists) timings (s): {[round(x, 3) for x in workload_c_times]}, median={med_c:.3f}s (target <= 75.0s), candidates_eval={res_c.candidates_evaluated}, suitable={res_c.candidates_suitable}, finalists={len(res_c.evaluated_finalist_outcomes)}, status={res_c.final_status.value}")
    print(f"Process Peak RSS: {_get_process_rss_mb():.2f} MB")
    print(f"Resource stats: {res_stats}")
    print(f"Evidence stats: {ev_stats}")
    print(f"Snapshot stats: {snap_stats}")
    print(f"DB SHA-256 : {hash_db_before} -> {hash_db_after} (integrity={db_integrity})")
    print(f"BAK SHA-256: {hash_bak_before} -> {hash_bak_after} (integrity={bak_integrity})")

    assert res_stats["retained_solution_refs"] == 0
    assert ev_stats["active_leases"] == 0
    assert snap_stats["active_snapshot_leases"] == 0
    assert db_integrity == "ok"
    assert bak_integrity == "ok"
    assert hash_db_before == hash_db_after
    assert hash_bak_before == hash_bak_after
    if not workload_c_only:
        assert med_a <= 15.0
        assert med_b_ms <= 100.0
    assert med_c <= 75.0


if __name__ == "__main__":
    main()
