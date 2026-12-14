"""Offline background job measurement. Run one horizon per interpreter."""
import argparse
import time
from unittest.mock import patch

from benchmarks.hybrid import (START, catalog, cs, compute_metrics, SatelliteCategory,
                               DataSourceStatus, ScreeningMode, _get_win_peak_memory_mb)
from app.models.collision import CollisionJobSubmitRequest
from app.services.collision_job_service import get_job_manager


def constellation():
    records = catalog(2000)
    records[0].category = SatelliteCategory.ISS
    for i, r in enumerate(records):
        shell, slot = divmod(i, 100)
        plane, member = divmod(slot, 10)
        r.mean_motion = 15.6 * (6750 / (6750 + 64 * shell)) ** 1.5
        r.inclination = 51.6 + shell * 1.5
        r.ra_of_asc_node = plane * 36.0 + shell * 7
        r.mean_anomaly = member * 36.0 + plane * 3.6
        if i == 10:
            r.ra_of_asc_node, r.mean_anomaly = .2, 359.88
        r.raw_omm.update(MEAN_MOTION=r.mean_motion, INCLINATION=r.inclination,
                         RA_OF_ASC_NODE=r.ra_of_asc_node, MEAN_ANOMALY=r.mean_anomaly)
    return records


def run(hours):
    records = constellation()
    cats = {c: [r for r in records if r.category == c] for c in SatelliteCategory}
    snapshot = cats, {}, {c: DataSourceStatus.PERSISTED for c in cats}, True, None
    manager = get_job_manager()
    req = CollisionJobSubmitRequest(mode=ScreeningMode.ALL_PAIRS, start_time=START,
        horizon_hours=hours, coarse_step_seconds=60, threshold_km=25, limit=1000)
    free = minimum = compute_metrics.memory()[1]
    from app.services.compute_engine import accelerator
    initial = compute_metrics.device(accelerator.bus or 0)
    peak = initial.get("used_vram_mib")
    print("Available MiB", free, "Initial device", initial, flush=True)
    with patch.object(cs.satellite_service, "capture_dataset_snapshot_with_token", lambda: snapshot):
        wall, cpu = time.perf_counter(), time.process_time()
        status, code = manager.submit_job(req)
        print("Admitted", code, flush=True)
        while status.status.value in ("queued", "running", "cancelling"):
            time.sleep(.1)
            minimum = min(minimum, compute_metrics.memory()[1])
            device = compute_metrics.device(accelerator.bus or 0)
            if "used_vram_mib" in device:
                peak = max(peak or 0, device["used_vram_mib"])
            status = manager.get_status(status.job_id)
        print("Sampled device peak MiB", peak, flush=True)
        print(status.status, status.error, "wall", time.perf_counter()-wall, "cpu", time.process_time()-cpu,
              "min free", minimum, _get_win_peak_memory_mb(), flush=True)
        result = manager.get_result(status.job_id)
        s = result.summary
        print(s.model_dump_json(), flush=True)
        assert s.completeness == "complete" and s.fully_screened_pairs == 1999000
        assert s.selected_objects == 2000 and s.unexamined_intervals == 0
        assert s.retained_events == s.total_events_detected and not s.is_count_incomplete
        assert (s.end_time_utc-s.start_time_utc).total_seconds() == hours * 3600
        ids = {e.event_id for e in result.events}
        for page in range(1, (s.retained_events + req.limit - 1) // req.limit):
            part = manager.get_result(status.job_id, page=page)
            assert part.summary.dataset_id == s.dataset_id
            ids.update(e.event_id for e in part.events)
        assert len(ids) == s.total_events_detected
        print("Unique retrieved", len(ids))
        assert s.coarse_step_seconds == 60 and s.threshold_km == 25


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hours", type=int, choices=[24, 72, 168])
    run(parser.parse_args().hours)
