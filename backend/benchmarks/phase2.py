"""Offline rolling and fresh screens. Run as python -m benchmarks.phase2."""
import argparse
import cProfile
import hashlib
import json
import os
import pstats
import sys
import time
from datetime import timedelta
from unittest.mock import patch

from app import config
from benchmarks.hybrid import (START, catalog, cs, engine, orbit_service, risk_service, ScreeningMode,
                               SatelliteCategory, DataSourceStatus, compute_metrics, _get_win_peak_memory_mb)
import numpy as np
import sgp4.api
import skyfield


def screen(n, hours, repetitions, sentinel, cached, jitter_us=0):
    records = catalog(n)
    records[0].category = SatelliteCategory.ISS
    # A crossing, instead of two nearly coincident objects at every sample.
    other = records[n // 2]
    other.ra_of_asc_node = other.raw_omm["RA_OF_ASC_NODE"] = .2
    other.mean_anomaly = other.raw_omm["MEAN_ANOMALY"] = 359.88
    by_cat = {c: [r for r in records if r.category == c] for c in SatelliteCategory}
    snap = by_cat, {}, {c: DataSourceStatus.PERSISTED for c in by_cat}, True
    token = cs.compute_dataset_id(records)
    original = cs._refine_candidate_intervals
    core = cs._run_screening_core
    retained = []
    def capture_core(*args, **kwargs):
        result = core(*args, **kwargs)
        retained[:] = result[1]
        return result

    def capture(candidates, *args, **kwargs):
        digest.update(np.asarray(candidates, dtype="<i8").tobytes())
        return original(candidates, *args, **kwargs)

    with (patch.object(cs.satellite_service, "capture_dataset_snapshot", lambda: snap),
          patch.object(cs.satellite_service, "capture_dataset_snapshot_with_token", lambda: (*snap, token)),
          patch.object(cs.satellite_service, "get_dataset_cache_token", lambda: token),
          patch.object(cs, "_run_screening_core", capture_core),
          patch.object(cs, "_refine_candidate_intervals", capture)):
        for i in range(repetitions):
            if not cached or i == 0:
                cs.clear_collision_cache()
            digest = hashlib.sha256()
            start = START + timedelta(minutes=5*i if sentinel else 0, microseconds=i*jitter_us)
            repeat = 100 if cached and i else 1
            cpu, wall = time.process_time(), time.perf_counter()
            for _ in range(repeat):
                result = cs.screen_collisions(
                    mode=ScreeningMode.SINGLE_VS_ALL if sentinel else ScreeningMode.SATELLITES_VS_DEBRIS,
                    start_time=start, horizon_hours=hours, step_seconds=60, threshold_km=5.,
                    target_norad_id=10000 if sentinel else None, limit=1000,
                    max_horizon_hours=168, _sentinel=sentinel)
            elapsed = (time.perf_counter()-wall)*1000/repeat
            cost = (time.process_time()-cpu)*1000/repeat
            s = result.summary
            events = retained if s.is_truncated else result.events
            assert len(events) == s.total_events_detected
            for e in events:
                risk = risk_service.assess_conjunction(e, s.completeness, start)
                digest.update(repr((e.object_a.norad_cat_id, e.object_b.norad_cat_id, e.tca_utc,
                                    e.minimum_separation_km, e.relative_velocity_gcrs_km_s,
                                    risk.risk_classification)).encode())
            diag = cs.get_last_screening_diagnostics() or {}
            print(json.dumps(dict(n=n, h=hours, scan=i, cached=s.served_from_cache,
                wall=round(elapsed,3), cpu=round(cost,3), normalized=round(100*cost/elapsed/os.cpu_count(),2),
                ram=_get_win_peak_memory_mb()["peak_working_set_mb"], free=compute_metrics.memory()[1],
                candidate=s.candidate_intervals, events=s.total_events_detected, pairs=s.fully_screened_pairs,
                signature=digest.hexdigest(), complete=s.completeness, job=s.compute,
                stages={k:v for k,v in diag.items() if k.endswith("_ms")})), flush=True)
            assert s.fully_screened_pairs == s.eligible_pairs and s.completeness == "complete"
            assert not s.is_count_incomplete
            assert s.served_from_cache == (cached and i > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("objects", type=int)
    parser.add_argument("hours", type=float)
    parser.add_argument("-r", type=int, default=3)
    parser.add_argument("--sentinel", action="store_true")
    parser.add_argument("--jitter-us", type=int, default=0)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.reference:
        config.FAST_SCREENING = config.FAST_SGP4 = False
        config.SENTINEL_STATE_CACHE_MIB = 0
    print(sys.version.split()[0], skyfield.__version__, np.__version__, sgp4.__version__,
          sgp4.api.accelerated, config.COMPUTE_THREADS, config.COMPUTE_CORES)
    profiler = cProfile.Profile(time.process_time)
    original_core = cs._run_screening_core
    def profiled(*a, **kw):
        return profiler.runcall(original_core, *a, **kw)
    mode = "gpu" if args.gpu and config.COMPUTE_MODE != "cpu" else "cpu"
    with (patch.object(engine, "requested", lambda: mode),
          patch.object(cs, "_run_screening_core", profiled if args.profile else original_core)):
        screen(args.objects, args.hours, args.r, args.sentinel, args.cached, args.jitter_us)
    if args.profile:
        pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(24)
