"""Resource admission and full-interval parity without live data."""
import time
from unittest.mock import patch

import numpy as np
import pytest

from app import config
from app.models.collision import CollisionJobSubmitRequest, CollisionJobStatus
from app.services import collision_job_service as jobs
from benchmarks.hybrid import START, catalog, cs, engine, ScreeningMode, SatelliteCategory, DataSourceStatus, risk_service
from tests.test_step2_spatial_screening import _circular_or_linear_evaluator


def test_resource_limits(monkeypatch):
    monkeypatch.setattr(engine.metrics, "memory", lambda: (16384, 4096))
    monkeypatch.setattr(config, "COMPUTE_THREADS", 2)
    monkeypatch.setattr(config, "COMPUTE_CORES", 12)
    monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "auto")
    plan = cs._compute_window_and_memory_budget
    for h in (24, 72, 168):
        window, batch = plan(2000, 1999000, 60*h + 1, timeout_seconds=300)
        assert 2 <= window < 60*h and 0 < batch <= cs.COLLISION_PAIR_BATCH_SIZE
    with pytest.raises(cs.InvalidParametersError, match="deadline"):
        plan(2000, 1999000, 4321, timeout_seconds=30)
    with pytest.raises(cs.InvalidParametersError, match="exceeds limit"):
        plan(2000, 1999000, 20161)
    monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "reference")
    with pytest.raises(cs.InvalidParametersError, match="pruning"):
        plan(2000, 1999000, 4321)
    monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "auto")
    for free in (512, None):
        monkeypatch.setattr(engine.metrics, "memory", lambda: (16384, free))
        with pytest.raises(cs.ScreeningOverloadError, match="RAM"):
            plan(2000, 1999000, 4321)
    monkeypatch.setenv("COLLISION_RAM_HEADROOM_MB", "-1")
    with pytest.raises(ValueError):
        config._parse_int_env("COLLISION_RAM_HEADROOM_MB", "1024", minimum=512)


def snapshot(records):
    cats = {c: [r for r in records if r.category == c] for c in SatelliteCategory}
    return cats, {}, {c: DataSourceStatus.PERSISTED for c in cats}, True


def test_boundary_candidates_and_risk(monkeypatch):
    records = catalog(3)
    records[0].category = SatelliteCategory.ISS
    # Crossings at a shared endpoint, between samples and in the short final interval.
    trajs = [dict(kind="linear_orbit", t0=START, p0=np.array([7000.+i, y, 0.]),
                  v0=np.array([0., v, 0.])) for i, (y, v) in enumerate([(0, 0), (-120, 1), (315, -1)])]
    evaluator = _circular_or_linear_evaluator(trajs)
    original = cs._refine_candidate_intervals
    runs = []
    def capture(candidates, *args, **kwargs):
        runs.append(sorted(candidates))
        return original(candidates, *args, **kwargs)

    monkeypatch.setattr(cs, "_refine_candidate_intervals", capture)
    monkeypatch.setattr(cs.satellite_service, "capture_dataset_snapshot", lambda: snapshot(records))
    outputs = []
    for mode, samples in (("reference", 100), ("ckdtree", 3)):
        monkeypatch.setenv("KESSLER_BROADPHASE_MODE", mode)
        monkeypatch.setattr(cs, "ORBIT_BATCH_MAX_OBJECT_TIME_SAMPLES", samples * 3)
        cs.clear_collision_cache()
        res = cs.screen_collisions(mode=ScreeningMode.ALL_PAIRS, start_time=START,
            horizon_hours=330/3600, step_seconds=60, threshold_km=5, evaluator=evaluator)
        assert res.summary.fully_screened_pairs == 3 and not res.summary.unexamined_intervals
        outputs.append([(e.object_a.norad_cat_id, e.object_b.norad_cat_id, e.tca_utc,
                         e.minimum_separation_km, e.relative_velocity_gcrs_km_s,
                         risk_service.assess_conjunction(e, res.summary.completeness, START).risk_classification)
                        for e in res.events])
    assert runs[0] == runs[1]
    assert outputs[0] == outputs[1]
    assert sorted(round((e[2]-START).total_seconds(), 1) for e in outputs[1]) == [120, 217.5, 315]


def test_paged_results(monkeypatch):
    records = catalog(100)
    records[0].category = SatelliteCategory.ISS
    records[50].raw_omm.update(RA_OF_ASC_NODE=.2, MEAN_ANOMALY=359.88)
    snap = snapshot(records)
    manager = jobs.get_job_manager()
    manager.reset_for_tests()
    with patch.object(cs.satellite_service, "capture_dataset_snapshot_with_token", lambda: (*snap, None)):
        req = CollisionJobSubmitRequest(mode=ScreeningMode.ALL_PAIRS, start_time=START,
            horizon_hours=1, coarse_step_seconds=60, threshold_km=25, limit=2, session_id="owner")
        job, _ = manager.submit_job(req)
        until = time.monotonic() + 15
        while job.status.value in ("queued", "running") and time.monotonic() < until:
            time.sleep(.02)
            job = manager.get_status(job.job_id, "owner")
        assert job.status == CollisionJobStatus.COMPLETED, job.error
        assert job.summary.total_events_detected > 2
        count = job.summary.total_events_detected
        pages = [manager.get_result(job.job_id, "owner", p) for p in range((count+1)//2)]
        assert all(p.summary.retained_events == count and p.summary.is_truncated for p in pages)
        assert len({e.event_id for p in pages for e in p.events}) == count
        with pytest.raises(jobs.JobAccessDeniedError):
            manager.get_result(job.job_id, "another", 1)
        with pytest.raises(cs.InvalidParametersError):
            manager.get_result(job.job_id, "owner", len(pages))
        monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "reference")
        monkeypatch.setattr(config, "FAST_SCREENING", False)
        cs.clear_collision_cache()
        res = cs.screen_collisions(mode=ScreeningMode.ALL_PAIRS, start_time=START, horizon_hours=1,
                                   step_seconds=60, threshold_km=25, limit=1000)
        assert res.events == [event for p in pages for event in p.events]
        assert res.summary.candidate_intervals == job.summary.candidate_intervals
    manager.reset_for_tests()


@pytest.mark.parametrize("failure", ["pressure", "allocation", "timeout", "incomplete"])
def test_worker_releases_resources(monkeypatch, failure):
    records = catalog(12)
    records[0].category = SatelliteCategory.ISS
    monkeypatch.setattr(cs.satellite_service, "capture_dataset_snapshot_with_token",
                        lambda: (*snapshot(records), None))
    manager = jobs.get_job_manager()
    manager.reset_for_tests()
    req = CollisionJobSubmitRequest(mode=ScreeningMode.ALL_PAIRS, start_time=START,
                                   horizon_hours=.1, coarse_step_seconds=60, threshold_km=25)
    expected = CollisionJobStatus.FAILED
    if failure == "pressure":
        monkeypatch.setattr(engine, "LARGE_SCREEN", 1)
        monkeypatch.setattr(cs, "ORBIT_BATCH_MAX_OBJECT_TIME_SAMPLES", len(records)*3)
        original = cs._propagate_window

        def pressure(*args, **kwargs):
            monkeypatch.setattr(engine.metrics, "memory", lambda: (16384, 400))
            return original(*args, **kwargs)

        monkeypatch.setattr(engine.metrics, "memory", lambda: (16384, 4096))
        monkeypatch.setattr(cs, "_propagate_window", pressure)
    elif failure == "allocation":
        def fail(*args, **kwargs):
            raise MemoryError()
        monkeypatch.setattr(cs, "_propagate_window", fail)
    elif failure == "timeout":
        monkeypatch.setattr(jobs, "COLLISION_BG_JOB_TIMEOUT_SECONDS", .000001)
        expected = CollisionJobStatus.TIMED_OUT
    else:
        monkeypatch.setattr(cs, "_broad_phase_screen_window", lambda *a, **k: True)
        expected = CollisionJobStatus.INCOMPLETE
    status, _ = manager.submit_job(req)
    limit = time.monotonic() + 5
    while status.status.value in ("queued", "running") and time.monotonic() < limit:
        time.sleep(.02)
        status = manager.get_status(status.job_id)
    assert status.status == expected, status
    assert not engine._active and engine._reserved == 0
    if expected == CollisionJobStatus.INCOMPLETE:
        assert manager.get_result(status.job_id).summary.completeness != "complete"
    elif expected == CollisionJobStatus.FAILED:
        assert status.error.status_code == 429
    manager.reset_for_tests()
