"""Offline SGP4 encounters. The third object is excluded from primary screening."""
import subprocess
import sys
import time
from datetime import timedelta
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from app.models.collision import CollisionJobStatus, CollisionJobSubmitRequest
from app.models.secondary_screening import PublicManeuverOptimizeRequest, SecondaryScreeningRequest
from app.routers import maneuver_router as router
from app.services import (
    catalog_refresh_service, collision_job_service, import_service, maneuver_service,
    optimization_service, secondary_screening_service,
)
from benchmarks.hybrid import START, catalog, cs, ScreeningMode, SatelliteCategory, risk_service
from tests.test_admission import snapshot


@pytest.fixture
def dataset(monkeypatch):
    secondary_screening_service.release_all_public_results()
    optimization_service.release_all_reconstructions()
    cs.clear_collision_cache()
    records = catalog(100)
    primary, partner, debris = records[0], records[50], records[-1]
    primary.category = SatelliteCategory.ISS
    partner.category = SatelliteCategory.STARLINK
    current = snapshot([primary, partner, debris])
    monkeypatch.setattr(cs.satellite_service, "capture_dataset_snapshot_with_token", lambda: (*current, None))
    monkeypatch.setattr(cs.satellite_service, "get_dataset_cache_token", lambda: None)
    monkeypatch.setattr(router.orbit_service, "KESSLER_DEMO_REFERENCE_TIME", START)
    yield current[0]
    secondary_screening_service.release_all_public_results()
    optimization_service.release_all_reconstructions()
    cs.clear_collision_cache()


def screen(dataset, node=.67, motion=15.508, threshold=25):
    partner = dataset[SatelliteCategory.STARLINK][0]
    partner.inclination, partner.mean_anomaly = 98., .0001
    partner.ra_of_asc_node, partner.mean_motion = node, motion
    partner.raw_omm.update(INCLINATION=98, MEAN_ANOMALY=.0001, RA_OF_ASC_NODE=node, MEAN_MOTION=motion)
    return cs.screen_collisions(mode=ScreeningMode.SATELLITES_VS_SATELLITES, start_time=START,
                                horizon_hours=24, step_seconds=60, threshold_km=threshold, limit=1000)


def request_for(event):
    return PublicManeuverOptimizeRequest(
        conjunction_event_id=event.event_id, dataset_id=event.dataset_id,
        target_norad_id=event.object_a.norad_cat_id, secondary_norad_id=event.object_b.norad_cat_id,
        burn_window_start_utc=event.tca_utc - timedelta(minutes=75),
        burn_window_end_utc=event.tca_utc - timedelta(minutes=15),
        evaluation_horizon_hours=6, max_candidates=8, evaluation_reference_time_utc=START,
    )


def test_cached_critical_optimization_and_secondary_after_refresh(dataset):
    first = screen(dataset)
    cached = screen(dataset)
    assert cached.summary.served_from_cache
    assert first.summary.selected_objects == 2 and first.summary.available_objects == 3
    event = min(cached.events, key=lambda e: e.minimum_separation_km)
    assert event.dataset_id == cs.compute_dataset_id(cs.catalog_records(dataset))
    assert risk_service.assess_conjunction(event, cached.summary.completeness, START).risk_classification.value == "CRITICAL"
    req = request_for(event)
    with pytest.raises(HTTPException) as exc:
        router.optimize_maneuver(req.model_copy(update={"dataset_id": "wrong"}))
    assert exc.value.status_code in (404, 422)
    dataset[SatelliteCategory.DEBRIS].clear()
    cs.invalidate_live_catalog()
    assert screen(dataset).summary.dataset_id != event.dataset_id
    dataset[SatelliteCategory.ISS].clear()
    with patch.object(cs.satellite_service, "capture_dataset_snapshot_with_token",
                      side_effect=AssertionError("live catalog read")):
        original = maneuver_service.build_simulation_context

        def refresh_during_search(*args, **kwargs):
            context = original(*args, **kwargs)
            import_service._invalidate()
            return context

        with patch.object(maneuver_service, "build_simulation_context", refresh_during_search):
            result = router.optimize_maneuver(req)
        try:
            assert result.dataset_id == event.dataset_id
            assert result.candidates_evaluated > 0 and result.finalist_references
            secondary = router.secondary_screen(SecondaryScreeningRequest(
                finalist_ref_id=result.finalist_references[0].finalist_ref_id, screening_horizon_hours=6
            ))
            assert secondary.dataset_id == event.dataset_id
            snap = cs.get_catalog_snapshot(secondary.dataset_id, secondary.dataset_metadata_digest)
            assert len(snap.materialize_records()) == 3
        finally:
            secondary_screening_service.release_public_result(result.result_id)


@pytest.mark.parametrize("node,motion,level", [
    (.67, 15.508, "CRITICAL"), (.824, 15.506, "HIGH"), (1.28, 15.5, "MODERATE"), (1.1, 15.5, "LOW")
])
def test_risk_independent_binding(dataset, node, motion, level):
    response = screen(dataset, node, motion)
    event = next(e for e in response.events if 5200 < (e.tca_utc - START).total_seconds() < 5400)
    assert risk_service.assess_conjunction(event, response.summary.completeness, START).risk_classification.value == level
    ctx, _ = maneuver_service.build_simulation_context(
        event.object_a.norad_cat_id, START, 6, START, conjunction=event,
        conjunction_screening_completeness=response.summary.completeness)
    try:
        cs.clear_collision_cache()
        assert cs.get_catalog_snapshot(ctx.dataset_id, ctx.dataset_metadata_digest)
        assert ctx.dataset_id == event.dataset_id
    finally:
        maneuver_service.release_simulation_context(ctx)


def test_expiry_and_empty_process_state(dataset, monkeypatch):
    monkeypatch.setattr(cs.config, "MANEUVER_MAX_CATALOG_SNAPSHOTS", 1)
    event = screen(dataset).events[0]
    req = request_for(event)
    dataset[SatelliteCategory.DEBRIS].clear()
    screen(dataset)
    with pytest.raises(HTTPException) as expired:
        router.optimize_maneuver(req)
    assert expired.value.status_code == 410
    cs.clear_collision_cache()
    with pytest.raises(HTTPException) as missing:
        router.optimize_maneuver(req)
    assert missing.value.status_code == 404 and "rerun screening" in missing.value.detail.lower()
    # A fresh interpreter may have a persisted provider catalog but no event registry.
    check = """
import sys
from fastapi import HTTPException
from app.routers.maneuver_router import optimize_maneuver, PublicManeuverOptimizeRequest
try:
    optimize_maneuver(PublicManeuverOptimizeRequest.model_validate_json(sys.stdin.read()))
except HTTPException as exc:
    assert exc.status_code == 404 and 'rerun screening' in exc.detail.lower()
else:
    raise AssertionError('An old event was accepted in a fresh process')
"""
    subprocess.run([sys.executable, "-c", check], text=True, input=req.model_dump_json(), check=True, timeout=30)


def test_orbital_identity_and_request_scope(dataset):
    first = screen(dataset)
    records = cs.catalog_records(dataset)
    original = cs.compute_dataset_id(records)
    assert catalog_refresh_service.compute_catalog_version(records) == original
    other = [r.model_copy(deep=True) for r in reversed(records)]
    other[0].retrieved_at += timedelta(days=1)
    other[0].epoch = other[0].epoch.replace("Z", "+00:00")
    other[0].raw_omm["MEAN_MOTION"] = str(other[0].raw_omm["MEAN_MOTION"])
    assert cs.compute_dataset_id(other) == original
    assert cs.compute_dataset_id(other[:-1]) != original
    other[0].epoch = "2026-11-29T06:00:00Z"
    assert cs.compute_dataset_id(other) != original
    records[0].mean_motion += .01
    assert cs.compute_dataset_id(records) != original
    records[0].mean_motion -= .01
    second = screen(dataset, threshold=20)
    assert first.summary.dataset_id == second.summary.dataset_id
    assert first.events[0].event_id != second.events[0].event_id

def test_background_job_pages_sessions_and_catalog_change(dataset):
    synchronous = screen(dataset)
    manager = collision_job_service.get_job_manager()
    manager.reset_for_tests()
    req = CollisionJobSubmitRequest(mode=ScreeningMode.SATELLITES_VS_SATELLITES,
        start_time=START, horizon_hours=24, coarse_step_seconds=60,
        threshold_km=25, limit=1, session_id="owner")
    try:
        job, _ = manager.submit_job(req)
        until = time.monotonic() + 15
        while job.status.value in ("queued", "running") and time.monotonic() < until:
            time.sleep(.02)
            job = manager.get_status(job.job_id, "owner")
        assert job.status == CollisionJobStatus.COMPLETED, job.error
        assert job.dataset_id == synchronous.summary.dataset_id
        reused, code = manager.submit_job(req)
        assert code == 200 and reused.job_id == job.job_id
        with pytest.raises(collision_job_service.JobAccessDeniedError):
            manager.get_result(job.job_id, "other")
        dataset[SatelliteCategory.DEBRIS].clear()
        import_service._invalidate()
        page = manager.get_result(job.job_id, "owner", page=1)
        assert page.summary.is_truncated
        event = page.events[0]
        assert event.event_id == synchronous.events[1].event_id
        assert event.dataset_id == job.dataset_id
        evidence, lease = cs.acquire_trusted_conjunction_evidence(event)
        try:
            snap = cs.get_catalog_snapshot(evidence.dataset_id, evidence.metadata_digest)
            assert len(snap.materialize_records()) == 3
        finally:
            cs.release_trusted_evidence_lease(lease)
    finally:
        manager.reset_for_tests()


def test_reference_time_and_starlink_membership(dataset, monkeypatch):
    original = screen(dataset)
    monkeypatch.setattr(router.orbit_service, "KESSLER_DEMO_REFERENCE_TIME", START + timedelta(minutes=1))
    later = screen(dataset)
    assert not later.summary.served_from_cache
    assert later.events[0].event_id != original.events[0].event_id
    assert later.summary.dataset_id == original.summary.dataset_id
    monkeypatch.setattr(router.orbit_service, "KESSLER_DEMO_REFERENCE_TIME", None)
    live = screen(dataset)
    assert live.events[0].event_id != original.events[0].event_id
    dataset[SatelliteCategory.STARLINK].append(catalog(4)[1])
    expanded = screen(dataset)
    assert expanded.summary.dataset_id != original.summary.dataset_id
    assert expanded.summary.selected_objects == 3
    assert cs.resolve_trusted_conjunction_by_id(original.events[0].event_id,
                                               original.summary.dataset_id)[0] == original.events[0]
