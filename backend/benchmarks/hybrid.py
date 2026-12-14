"""Offline, bounded screening benchmark. Run from backend with python -m benchmarks.hybrid."""
import argparse
import json
import os
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from app import config
import numpy as np
from app.services import collision_service as cs, compute_engine as engine, compute_metrics, orbit_service, risk_service
from app.models.collision import ScreeningMode
from app.models.satellite import DataSourceStatus, SatelliteCategory
from benchmarks.benchmark_step2_ab import _get_win_peak_memory_mb
from tests.test_step2_spatial_screening import _make_sat

START = datetime(2026, 11, 28, 6, tzinfo=timezone.utc)


def catalog(n):
    records = []
    for i in range(n):
        cat = SatelliteCategory.STARLINK if i < n//2 else SatelliteCategory.DEBRIS
        rec = _make_sat(10000+i, cat, f"SIM-{i}")
        phase, node = (i * 137.50776) % 360, (i * 29.782) % 360
        if i == n//2:
            phase, node = 0.02, 0.0
        rec.mean_anomaly, rec.ra_of_asc_node = phase, node
        rec.raw_omm.update(MEAN_ANOMALY=phase, RA_OF_ASC_NODE=node)
        records.append(rec)
    return records


def measure(mode, label, fn):
    stop = threading.Event()
    samples = []

    def monitor():
        while not stop.is_set():
            ram, free = compute_metrics.memory()
            samples.append((ram - free if ram else None, compute_metrics.device(engine.accelerator.bus or 0)))
            stop.wait(.05)

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    try:
        with patch.object(engine, "requested", return_value=mode):
            start, cpu = time.perf_counter(), time.process_time()
            result = fn()
            elapsed, cost = time.perf_counter()-start, time.process_time()-cpu
    finally:
        stop.set()
        worker.join()
    job = engine.status()["last"]
    print(json.dumps(dict(label=label, requested=mode, actual=job["engine"], state=job["state"],
        reason=job["reason"], ms=round(elapsed*1000, 2), cpu_ms=round(cost*1000, 2),
        normalized_cpu=round(cost*100/elapsed/(os.cpu_count() or 1), 2),
        peak_host_mib=max((r for r, _ in samples if r), default=None),
        peak_device_mib=max((d["used_vram_mib"] for _, d in samples if "used_vram_mib" in d), default=None),
        peak_gpu_pct=max((d["device_gpu"] for _, d in samples if "device_gpu" in d), default=None),
        process_high_water=_get_win_peak_memory_mb(), batches=job["gpu_batches"],
        kernel_ms=round(job["kernel_ms"], 3), stages=job["stages"],
        pool_mib=round(job["peak_pool_mib"], 3), transfer_ms=round(job["transfer_ms"], 3))), flush=True)
    return result


def screen(n, modes):
    records = catalog(n)
    pairs = [(a, b) for a in range(n//2) for b in range(n//2, n)]
    dataset = cs.compute_dataset_id(records)
    original = cs._refine_candidate_intervals
    reference = None
    for mode in modes:
        orbit_service.clear_satellite_cache()
        for phase in ("cold-catalog", "warm"):
            captured = []
            def refine(candidates, *args, **kwargs):
                captured.extend(candidates)
                return original(candidates, *args, **kwargs)

            def run():
                return cs._run_screening_core(ScreeningMode.SATELLITES_VS_DEBRIS, START, START, "explicit",
                    .25, 60, 5., None, None, records, pairs, n, 0, [],
                    {r.category: DataSourceStatus.PERSISTED for r in records},
                    DataSourceStatus.PERSISTED, False, True, dataset)

            with patch.object(cs, "_refine_candidate_intervals", refine):
                summary, events, complete = measure(mode, f"{n}-{phase}", run)
            signature = [(e.object_a.norad_cat_id, e.object_b.norad_cat_id, e.tca_utc,
                          e.minimum_separation_km, risk_service.assess_conjunction(
                              e, summary.completeness, START).risk_classification) for e in events]
            print("pairs/candidates/events", len(pairs), len(captured), len(events), summary.completeness)
            assert complete and summary.fully_screened_pairs == len(pairs)
            if reference is None:
                reference = (captured, signature)
            assert reference == (captured, signature)
            if mode == "gpu":
                assert summary.compute["engine"] == "cpu+cuda", summary.compute


def maneuver(modes):
    from tests.test_secondary_screening import BASE_TIME, _setup_synthetic_catalog_encounter
    from app.services import optimization_service as opt, satellite_service, maneuver_service
    with tempfile.TemporaryDirectory() as tmp, patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", tmp+"/test.db"):
        satellite_service.reset_cache()
        _, ev, prop, _ = _setup_synthetic_catalog_encounter()
        request = opt.OptimizationRequest(target_norad_id=25544, secondary_norad_id=34454,
            conjunction_event_id=ev.event_id, burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME+timedelta(minutes=20), max_candidates=8,
            evaluation_horizon_hours=4, min_delta_v_m_s=.5, max_delta_v_m_s=5, target_separation_km=3)
        reference = None
        with patch.object(orbit_service, "propagate_batch", side_effect=prop):
            for mode in modes:
                maneuver_service.clear_maneuver_cache()
                result = measure(mode, "maneuver", lambda: opt.optimize_avoidance_maneuver(
                    request, ev, evaluation_reference_time_utc=BASE_TIME))
                signature = [(c.burn_time_utc, c.candidate_status,
                              c.post_maneuver_closest_approach.minimum_separation_km) for c in result.all_candidates]
                assert len(signature) == 8 and (reference is None or reference == signature)
                reference = signature
                opt.release_all_reconstructions()
                print("evaluated/suitable", len(signature), result.candidates_suitable)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="*", type=int, default=[40, 500, 2000], choices=[40, 500, 2000])
    parser.add_argument("--maneuver", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    modes = ["cpu"] if args.cpu_only or config.COMPUTE_MODE == "cpu" else ["cpu", "gpu"]
    print(sys.version, np.__version__, cs._get_broadphase_mode(), "float64", engine.status())
    for n in args.sizes:
        screen(n, modes)
    if args.maneuver:
        maneuver(modes)
    print(engine.accelerator.status())
