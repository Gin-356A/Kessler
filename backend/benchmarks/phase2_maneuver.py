"""Run bounded deterministic DOP853 measurements in an isolated catalog."""
import argparse
import cProfile
import hashlib
import pstats
import tempfile
import time
from datetime import timedelta
from unittest.mock import patch

from app.services import maneuver_service, optimization_service as opt, orbit_service, satellite_service
from tests.test_secondary_screening import BASE_TIME, _setup_synthetic_catalog_encounter


def run(hours, repeats):
    _, event, prop, _ = _setup_synthetic_catalog_encounter()
    start = event.tca_utc - timedelta(hours=hours)
    req = opt.OptimizationRequest(target_norad_id=25544, secondary_norad_id=34454,
        conjunction_event_id=event.event_id, burn_window_start_utc=start,
        burn_window_end_utc=event.tca_utc - timedelta(minutes=30), evaluation_horizon_hours=4,
        target_separation_km=500, max_candidates=3)
    with patch.object(orbit_service, "propagate_batch", prop):
        for _ in range(repeats):
            maneuver_service.clear_maneuver_cache()
            t, cpu = time.perf_counter(), time.process_time()
            res = opt.optimize_avoidance_maneuver(req, event, evaluation_reference_time_utc=start)
            elapsed, cost = time.perf_counter()-t, time.process_time()-cpu
            assert res.candidates_evaluated == 3 and not res.global_budget_exhausted
            values = [(c.burn_time_utc, c.delta_v, c.candidate_status, c.post_maneuver_closest_approach)
                      for c in res.all_candidates]
            print(hours, round(elapsed*1000, 2), round(cost*1000, 2), res.status,
                  hashlib.sha256(repr(values).encode()).hexdigest(), flush=True)
            opt.release_all_reconstructions()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", tmp+"/test.db"):
        satellite_service.reset_cache()
        if args.profile:
            profiler = cProfile.Profile(time.process_time)
            profiler.runcall(run, 6, 1)
            pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(20)
        else:
            for hours in [6, 9]:
                run(hours, 3)
