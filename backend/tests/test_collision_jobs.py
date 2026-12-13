import asyncio
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import Response

os.environ["KESSLER_SKIP_PRELOAD"] = "1"

from app.models.collision import (
    CollisionJobStatus,
    CollisionJobSubmitRequest,
    CollisionScreenResponse,
    ScreeningCompleteness,
    ScreeningMode,
    ScreeningSummary,
)
from app.models.satellite import DataFreshness, DataSourceStatus, SatelliteCategory, SatelliteRecord
from app.routers import collision_router
from app.services import collision_job_service, collision_service
from app.services.collision_job_service import (
    JobAccessDeniedError,
    JobExpiredError,
    JobNotReadyError,
    JobTerminalError,
    ScreeningJobManager,
)
from app.services.collision_service import ScreeningOverloadError
from app.services.orbit_service import InvalidParametersError
from tests.test_satellites import DEBRIS_CSV, SAMPLE_CSV, STARLINK_CSV
from app.services import satellite_service

BASE_TIME = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)


def _make_record(norad_id: int, category: SatelliteCategory, name: str) -> SatelliteRecord:
    return SatelliteRecord(
        object_name=name,
        norad_cat_id=norad_id,
        category=category,
        epoch="2024-06-15T10:30:00.000000",
        retrieved_at=BASE_TIME,
        source_category="synthetic_test",
        raw_omm={"EPOCH": "2024-06-15T10:30:00.000000"},
    )


def _sample_catalog():
    return (
        {
            SatelliteCategory.ISS: [_make_record(25544, SatelliteCategory.ISS, "ISS (ZARYA)")],
            SatelliteCategory.STARLINK: [
                _make_record(44713, SatelliteCategory.STARLINK, "STARLINK-1007"),
                _make_record(44714, SatelliteCategory.STARLINK, "STARLINK-1008"),
            ],
            SatelliteCategory.DEBRIS: [
                _make_record(34602, SatelliteCategory.DEBRIS, "COSMOS 2251 DEB"),
                _make_record(34603, SatelliteCategory.DEBRIS, "COSMOS 2251 DEB 2"),
            ],
        },
        {
            SatelliteCategory.ISS: [],
            SatelliteCategory.STARLINK: [],
            SatelliteCategory.DEBRIS: [],
        },
        {
            SatelliteCategory.ISS: DataSourceStatus.LIVE,
            SatelliteCategory.STARLINK: DataSourceStatus.LIVE,
            SatelliteCategory.DEBRIS: DataSourceStatus.LIVE,
        },
        False,
        "tok_1",
    )


def _fake_screen_response(dataset_id: str = "test_ds_1", ref_time: datetime = BASE_TIME) -> CollisionScreenResponse:
    summary = ScreeningSummary(
        screening_id="scr_test_1",
        dataset_id=dataset_id,
        screening_mode=ScreeningMode.SATELLITES_VS_DEBRIS,
        start_time_utc=ref_time,
        end_time_utc=ref_time + timedelta(hours=24),
        generated_at_utc=ref_time,
        evaluation_reference_time_utc=ref_time,
        horizon_hours=24.0,
        coarse_step_seconds=60,
        threshold_km=15.0,
        result_limit=100,
        available_objects=5,
        selected_objects=5,
        filtered_out_objects=0,
        eligible_pairs=6,
        fully_screened_pairs=6,
        partially_screened_pairs=0,
        unprocessed_pairs=0,
        skipped_pairs=0,
        failed_objects=0,
        failed_propagation_samples=0,
        candidate_intervals=0,
        subdivided_intervals=0,
        unresolved_intervals=0,
        unexamined_intervals=0,
        refinement_failures=0,
        total_events_detected=0,
        retained_events=0,
        returned_events=0,
        is_truncated=False,
        is_count_incomplete=False,
        served_from_cache=False,
        computation_time_ms=10.0,
        data_source_status="live",
        freshness=DataFreshness.FRESH,
        offline_mode=False,
        reference_time_mode="explicit",
        completeness=ScreeningCompleteness.COMPLETE,
    )
    return CollisionScreenResponse(summary=summary, events=[])


@pytest.fixture(autouse=True)
def _clean_manager_and_slots():
    mgr = collision_job_service.get_job_manager()
    mgr.reset_for_tests()
    yield
    mgr.shutdown()
    mgr.reset_for_tests()


def _wait_until(predicate, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_submit_validation_errors():
    mgr = collision_job_service.get_job_manager()
    with patch("app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token", return_value=_sample_catalog()):
        with pytest.raises(InvalidParametersError):
            mgr.submit_job(CollisionJobSubmitRequest(horizon_hours=168.0, start_time=BASE_TIME, coarse_step_seconds=5))
        with pytest.raises(InvalidParametersError):
            mgr.submit_job(CollisionJobSubmitRequest(mode=ScreeningMode.SINGLE_VS_ALL, target_norad_id=None, start_time=BASE_TIME))
        with pytest.raises(InvalidParametersError):
            mgr.submit_job(CollisionJobSubmitRequest(category="invalid_cat", start_time=BASE_TIME))


def test_queue_capacity_limit_and_429_router():
    mgr = collision_job_service.get_job_manager()
    blocker = threading.Event()
    entered = threading.Event()

    def _blocking_core(*args, **kwargs):
        entered.set()
        blocker.wait(timeout=5.0)
        if kwargs.get("diag_out") is not None:
            kwargs["diag_out"].update({"algorithm": "ckdtree"})
        resp = _fake_screen_response()
        return resp.summary, resp.events, False

    with (
        patch("app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token", return_value=_sample_catalog()),
        patch("app.services.collision_job_service.collision_service._run_screening_core", side_effect=_blocking_core),
    ):
        # 1 running job
        j0, code0 = mgr.submit_job(CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=1.0))
        assert code0 == 202
        assert _wait_until(entered.is_set)

        # 4 queued jobs (unique horizons so they don't deduplicate)
        queued_ids = []
        for idx in range(4):
            j, code = mgr.submit_job(CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=float(idx + 2)))
            assert code == 202
            assert j.status == CollisionJobStatus.QUEUED
            assert j.queue_position == idx + 1
            queued_ids.append(j.job_id)

        # 5th queued job exceeds COLLISION_BG_MAX_QUEUED_JOBS=4
        with pytest.raises(ScreeningOverloadError):
            mgr.submit_job(CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=10.0))

        # Verify router returns 429 with Retry-After via _handle_job_error
        with pytest.raises(collision_router.HTTPException) as exc_info:
            collision_router.submit_collision_job(
                CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=10.0),
                Response(),
            )
        assert exc_info.value.status_code == 429
        assert "Retry-After" in (exc_info.value.headers or {})

        blocker.set()
        assert _wait_until(lambda: mgr.get_status(queued_ids[-1]).status == CollisionJobStatus.COMPLETED)


def test_shared_sync_and_background_execution_slot():
    mgr = collision_job_service.get_job_manager()
    entered = threading.Event()
    release_bg = threading.Event()

    def _bg_core(*args, **kwargs):
        entered.set()
        release_bg.wait(timeout=5.0)
        if kwargs.get("diag_out") is not None:
            kwargs["diag_out"].update({"algorithm": "ckdtree"})
        resp = _fake_screen_response()
        return resp.summary, resp.events, False

    with (
        patch("app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token", return_value=_sample_catalog()),
        patch("app.services.collision_job_service.collision_service._run_screening_core", side_effect=_bg_core),
    ):
        j, _ = mgr.submit_job(CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=1.0))
        assert _wait_until(entered.is_set)

        # Sync slot acquisition must see capacity busy (non-blocking timeout=0.05)
        assert collision_service.acquire_execution_slot(timeout=0.05) is False

        release_bg.set()
        assert _wait_until(lambda: mgr.get_status(j.job_id).status == CollisionJobStatus.COMPLETED)
        # Slot must be released after background job completes
        assert collision_service.acquire_execution_slot(timeout=0.5) is True
        collision_service.release_execution_slot()


def test_concurrent_dedup_and_consumer_count_cancellation():
    mgr = collision_job_service.get_job_manager()
    entered = threading.Event()
    release_bg = threading.Event()

    def _bg_core(*args, **kwargs):
        entered.set()
        release_bg.wait(timeout=5.0)
        if kwargs.get("diag_out") is not None:
            kwargs["diag_out"].update({"algorithm": "ckdtree"})
        resp = _fake_screen_response()
        return resp.summary, resp.events, False

    with (
        patch("app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token", return_value=_sample_catalog()),
        patch("app.services.collision_job_service.collision_service._run_screening_core", side_effect=_bg_core),
    ):
        req = CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=6.0, session_id="s1")
        j1, code1 = mgr.submit_job(req)
        assert code1 == 202
        assert _wait_until(entered.is_set)

        # Equivalent request joins existing job
        j2, code2 = mgr.submit_job(CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=6.0, session_id="s1"))
        assert code2 == 202
        assert j2.job_id == j1.job_id
        assert j2.deduplicated is True

        # First cancel decrements consumer_count without aborting running job
        c1 = mgr.cancel_job(j1.job_id, session_id="s1")
        assert c1.status == CollisionJobStatus.RUNNING

        release_bg.set()
        assert _wait_until(lambda: mgr.get_status(j1.job_id, session_id="s1").status == CollisionJobStatus.COMPLETED)


def test_queued_and_running_cancellation_and_race():
    mgr = collision_job_service.get_job_manager()
    entered = threading.Event()
    allow_finish = threading.Event()

    def _cancellable_core(*args, **kwargs):
        cancel_event = kwargs["cancel_event"]
        entered.set()
        allow_finish.wait(timeout=5.0)
        if kwargs.get("diag_out") is not None:
            kwargs["diag_out"].update({"cancelled": cancel_event.is_set()})
        resp = _fake_screen_response()
        return resp.summary, resp.events, False

    with (
        patch("app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token", return_value=_sample_catalog()),
        patch("app.services.collision_job_service.collision_service._run_screening_core", side_effect=_cancellable_core),
    ):
        j1, _ = mgr.submit_job(CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=2.0))
        assert _wait_until(entered.is_set)

        j2, _ = mgr.submit_job(CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=3.0))
        assert j2.status == CollisionJobStatus.QUEUED

        # Cancel queued job immediately
        c2 = mgr.cancel_job(j2.job_id)
        assert c2.status == CollisionJobStatus.CANCELLED

        # Cancel running job -> CANCELLING -> CANCELLED (even though core returned a response)
        c1 = mgr.cancel_job(j1.job_id)
        assert c1.status == CollisionJobStatus.CANCELLING
        allow_finish.set()

        assert _wait_until(lambda: mgr.get_status(j1.job_id).status == CollisionJobStatus.CANCELLED)
        with pytest.raises(JobTerminalError) as exc_info:
            mgr.get_result(j1.job_id)
        assert exc_info.value.code == "cancelled"


def test_snapshot_isolation_and_per_job_diagnostics():
    mgr = collision_job_service.get_job_manager()
    cat_a, warns_a, origins_a, off_a, tok_a = _sample_catalog()
    seen_counts = []

    def _inspect_core(*args, **kwargs):
        selected = kwargs["selected"] if "selected" in kwargs else next(a for a in args if isinstance(a, list))
        total = len(selected)
        seen_counts.append(total)
        if kwargs.get("diag_out") is not None:
            kwargs["diag_out"].update({"total_records_in_snapshot": total})
        resp = _fake_screen_response()
        return resp.summary, resp.events, False

    with (
        patch("app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token", return_value=(cat_a, warns_a, origins_a, off_a, tok_a)),
        patch("app.services.collision_job_service.collision_service._run_screening_core", side_effect=_inspect_core),
    ):
        j, _ = mgr.submit_job(CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=4.0))
        # Mutate caller's lists after submit_job returns
        cat_a[SatelliteCategory.DEBRIS].clear()

        assert _wait_until(lambda: mgr.get_status(j.job_id).status == CollisionJobStatus.COMPLETED)
        status = mgr.get_status(j.job_id)
        assert seen_counts == [5]
        assert status.diagnostics == {"total_records_in_snapshot": 5}


def test_ttl_expiration_tombstone_and_session_isolation():
    mgr = ScreeningJobManager()
    def _ok_core(*args, **kwargs):
        if kwargs.get("diag_out") is not None:
            kwargs["diag_out"].update({"ok": True})
        resp = _fake_screen_response()
        return resp.summary, resp.events, False

    with (
        patch("app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token", return_value=_sample_catalog()),
        patch("app.services.collision_job_service.collision_service._run_screening_core", side_effect=_ok_core),
    ):
        j, _ = mgr.submit_job(CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=5.0, session_id="owner_A"))
        assert _wait_until(lambda: mgr.get_status(j.job_id, session_id="owner_A").status == CollisionJobStatus.COMPLETED)

        # Wrong session cannot access status, cancel, or result
        with pytest.raises(JobAccessDeniedError):
            mgr.get_status(j.job_id, session_id="owner_B")
        with pytest.raises(JobAccessDeniedError):
            mgr.get_result(j.job_id, session_id="owner_B")

        # Expire via monotonic clock jump
        with mgr._lock:
            job = mgr._jobs[j.job_id]
            job.expires_at_mono = time.monotonic() - 1.0
            mgr._purge_expired_locked()

        with pytest.raises(JobExpiredError):
            mgr.get_status(j.job_id, session_id="owner_A")
        with pytest.raises(JobExpiredError):
            mgr.get_result(j.job_id, session_id="owner_A")
        with pytest.raises(KeyError):
            mgr.get_status("nonexistent_job_id")


def test_real_engine_small_synthetic_and_router_flow():
    iss_recs, iss_warns = satellite_service._parse_csv(SAMPLE_CSV, SatelliteCategory.ISS, "iss")
    sl_recs, sl_warns = satellite_service._parse_csv(STARLINK_CSV, SatelliteCategory.STARLINK, "starlink")
    deb_recs, deb_warns = satellite_service._parse_csv(DEBRIS_CSV, SatelliteCategory.DEBRIS, "cosmos-2251-debris")
    real_cat = (
        {
            SatelliteCategory.ISS: iss_recs,
            SatelliteCategory.STARLINK: sl_recs,
            SatelliteCategory.DEBRIS: deb_recs,
        },
        {
            SatelliteCategory.ISS: iss_warns,
            SatelliteCategory.STARLINK: sl_warns,
            SatelliteCategory.DEBRIS: deb_warns,
        },
        {
            SatelliteCategory.ISS: DataSourceStatus.LIVE,
            SatelliteCategory.STARLINK: DataSourceStatus.LIVE,
            SatelliteCategory.DEBRIS: DataSourceStatus.LIVE,
        },
        False,
        "tok_real",
    )

    with patch(
        "app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token",
        return_value=real_cat,
    ):
        resp = Response()
        submitted = collision_router.submit_collision_job(
            CollisionJobSubmitRequest(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                coarse_step_seconds=60,
                threshold_km=15.0,
            ),
            resp,
            x_kessler_session_id="sess_real",
        )
        assert resp.status_code == 202
        assert _wait_until(
            lambda: collision_router.get_collision_job_status(
                submitted.job_id, x_kessler_session_id="sess_real"
            ).status
            == CollisionJobStatus.COMPLETED,
            timeout=10.0,
        )
        result = collision_router.get_collision_job_result(
            submitted.job_id, x_kessler_session_id="sess_real"
        )
        assert result.summary.completeness == ScreeningCompleteness.COMPLETE
        assert result.summary.eligible_pairs > 0


def test_1000_returned_events_all_ten_risk_batches_and_rejection():
    from app.models.collision import ConjunctionEvent, ConjunctionObjectState
    from app.models.orbit import CartesianPosition, CartesianVelocity
    from app.models.satellite import DataFreshness
    from app.routers import risk_router
    PublicRiskAssessRequest = risk_router.PublicRiskAssessRequest

    mgr = collision_job_service.get_job_manager()
    cat, warns, origins, off, tok = _sample_catalog()
    iss_rec = cat[SatelliteCategory.ISS][0]
    deb_rec = cat[SatelliteCategory.DEBRIS][0]

    def _make_ev(idx: int, maneuverable: bool, sep_km: float) -> ConjunctionEvent:
        obj_a = ConjunctionObjectState(
            norad_cat_id=iss_rec.norad_cat_id if maneuverable else deb_rec.norad_cat_id,
            object_name=iss_rec.object_name if maneuverable else deb_rec.object_name,
            category=SatelliteCategory.ISS if maneuverable else SatelliteCategory.DEBRIS,
            orbital_epoch_utc=BASE_TIME.isoformat(),
            retrieved_at_utc=BASE_TIME,
            orbital_element_age_at_tca_seconds=3600.0,
            data_source_status="live",
            freshness=DataFreshness.FRESH,
            position_gcrs_km=CartesianPosition(x_km=7000.0, y_km=0.0, z_km=0.0),
            velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=7.5, vz_km_s=0.0, speed_km_s=7.5),
        )
        obj_b = ConjunctionObjectState(
            norad_cat_id=deb_rec.norad_cat_id,
            object_name=deb_rec.object_name,
            category=SatelliteCategory.DEBRIS,
            orbital_epoch_utc=BASE_TIME.isoformat(),
            retrieved_at_utc=BASE_TIME,
            orbital_element_age_at_tca_seconds=3600.0,
            data_source_status="live",
            freshness=DataFreshness.FRESH,
            position_gcrs_km=CartesianPosition(x_km=7000.0 + sep_km, y_km=0.0, z_km=0.0),
            velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=-7.5, vz_km_s=0.0, speed_km_s=7.5),
        )
        return ConjunctionEvent(
            event_id=f"ev_1k_{idx}",
            dataset_id="ds_1k_test",
            object_a=obj_a,
            object_b=obj_b,
            tca_utc=BASE_TIME + timedelta(hours=1, seconds=idx),
            time_until_tca_seconds=3600.0 + idx,
            has_passed=False,
            minimum_separation_km=sep_km,
            relative_speed_km_s=15.0,
            relative_position_gcrs_km=CartesianPosition(x_km=sep_km, y_km=0.0, z_km=0.0),
            relative_velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=-15.0, vz_km_s=0.0, speed_km_s=15.0),
            achieved_tolerance_seconds=0.005,
            is_boundary_constrained=False,
            refinement_status="converged",
        )

    # 900 closest passive events + 100 maneuverable events (top 1000 returned), plus 500 unreturned maneuverable tail events
    all_events = (
        [_make_ev(i, False, 0.5 + i * 0.001) for i in range(900)]
        + [_make_ev(900 + i, True, 2.0 + i * 0.001) for i in range(600)]
    )

    def _core_1500(*args, **kwargs):
        base = _fake_screen_response(dataset_id="ds_1k_test")
        summary = base.summary.model_copy(
            update={
                "completeness": ScreeningCompleteness.PARTIAL,
                "total_events_detected": len(all_events),
                "retained_events": len(all_events),
                "returned_events": 1000,
                "is_truncated": True,
            }
        )
        return summary, all_events, False

    collision_service.clear_collision_cache()
    with (
        patch(
            "app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token",
            return_value=(cat, warns, origins, off, tok),
        ),
        patch("app.services.collision_job_service.collision_service._run_screening_core", side_effect=_core_1500),
    ):
        resp = Response()
        submitted = collision_router.submit_collision_job(
            CollisionJobSubmitRequest(
                mode=ScreeningMode.ALL_PAIRS,
                start_time=BASE_TIME,
                horizon_hours=24.0,
                coarse_step_seconds=120,
                threshold_km=15.0,
                limit=1000,
            ),
            resp,
            x_kessler_session_id="sess_1k",
        )
        assert resp.status_code == 202
        assert _wait_until(
            lambda: collision_router.get_collision_job_status(
                submitted.job_id, x_kessler_session_id="sess_1k"
            ).status
            == CollisionJobStatus.INCOMPLETE,
            timeout=10.0,
        )
        screen_res = collision_router.get_collision_job_result(
            submitted.job_id, x_kessler_session_id="sess_1k"
        )
        assert len(screen_res.events) == 1000
        assert screen_res.summary.completeness == ScreeningCompleteness.PARTIAL

        # Assess all 1,000 returned events in 10 batches of 100
        total_assessed = 0
        for start in range(0, 1000, 100):
            batch_ids = [ev.event_id for ev in screen_res.events[start : start + 100]]
            risk_resp = risk_router.assess_risk(
                PublicRiskAssessRequest(
                    conjunction_event_ids=batch_ids,
                    reference_time_utc=BASE_TIME,
                )
            )
            assert risk_resp.summary.total_assessed == 100
            total_assessed += risk_resp.summary.total_assessed
        assert total_assessed == 1000

        # Unknown event rejection -> 404
        with pytest.raises(collision_router.HTTPException) as exc_unknown:
            risk_router.assess_risk(
                PublicRiskAssessRequest(conjunction_event_ids=["ev_does_not_exist"], reference_time_utc=BASE_TIME)
            )
        assert exc_unknown.value.status_code == 404

        # Evidence expiration / cache clear -> 404
        collision_service.clear_collision_cache()
        with pytest.raises(collision_router.HTTPException) as exc_expired:
            risk_router.assess_risk(
                PublicRiskAssessRequest(conjunction_event_ids=[screen_res.events[0].event_id], reference_time_utc=BASE_TIME)
            )
        assert exc_expired.value.status_code == 404


def test_168h_background_screening_capabilities_and_workload_guards():
    from app.services import orbit_service

    # 1. /api/orbits and sync /api/collisions/screen remain capped at 72h
    with pytest.raises(InvalidParametersError):
        orbit_service.generate_trajectory_timestamps(start_time=BASE_TIME, duration_hours=168.0, step_seconds=120)
    with pytest.raises(InvalidParametersError):
        collision_service._validate_screening_params(
            ScreeningMode.SATELLITES_VS_DEBRIS, 168.0, 120, 15.0, 100, None, None
        )

    # 2. Capabilities endpoint exposes 72h sync vs 168h background
    caps = collision_router.get_collision_capabilities()
    assert caps.sync_max_horizon_hours == 72.0
    assert caps.bg_max_horizon_hours == 168.0

    # 3. 2,000-object 168h @ 120s workload (10,074,960,000 pair-intervals) is rejected at budget check
    #    under default limits (isolated from inherited environment overrides)
    with patch.object(collision_service, "COLLISION_MAX_COARSE_PAIR_INTERVALS", 450_000_000):
        with pytest.raises(InvalidParametersError):
            collision_service._compute_window_and_memory_budget(2000, 1999000, 5041)

    # 4. Small synthetic 168h background job completes cleanly via real engine
    iss_recs, iss_warns = satellite_service._parse_csv(SAMPLE_CSV, SatelliteCategory.ISS, "iss")
    sl_recs, sl_warns = satellite_service._parse_csv(STARLINK_CSV, SatelliteCategory.STARLINK, "starlink")
    deb_recs, deb_warns = satellite_service._parse_csv(DEBRIS_CSV, SatelliteCategory.DEBRIS, "cosmos-2251-debris")
    real_cat = (
        {
            SatelliteCategory.ISS: iss_recs,
            SatelliteCategory.STARLINK: sl_recs,
            SatelliteCategory.DEBRIS: deb_recs,
        },
        {
            SatelliteCategory.ISS: iss_warns,
            SatelliteCategory.STARLINK: sl_warns,
            SatelliteCategory.DEBRIS: deb_warns,
        },
        {
            SatelliteCategory.ISS: DataSourceStatus.LIVE,
            SatelliteCategory.STARLINK: DataSourceStatus.LIVE,
            SatelliteCategory.DEBRIS: DataSourceStatus.LIVE,
        },
        False,
        "tok_168h",
    )
    with patch(
        "app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token",
        return_value=real_cat,
    ):
        resp = Response()
        submitted = collision_router.submit_collision_job(
            CollisionJobSubmitRequest(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=168.0,
                coarse_step_seconds=120,
                threshold_km=15.0,
            ),
            resp,
            x_kessler_session_id="sess_168",
        )
        assert resp.status_code == 202
        assert _wait_until(
            lambda: collision_router.get_collision_job_status(
                submitted.job_id, x_kessler_session_id="sess_168"
            ).status
            == CollisionJobStatus.COMPLETED,
            timeout=15.0,
        )
        res = collision_router.get_collision_job_result(
            submitted.job_id, x_kessler_session_id="sess_168"
        )
        assert res.summary.horizon_hours == 168.0
        assert res.summary.completeness == ScreeningCompleteness.COMPLETE


def test_evidence_rehydration_across_multiple_jobs():
    from app.models.collision import ConjunctionEvent, ConjunctionObjectState
    from app.models.orbit import CartesianPosition, CartesianVelocity
    from app.models.satellite import DataFreshness
    from app.routers import risk_router
    PublicRiskAssessRequest = risk_router.PublicRiskAssessRequest

    cat, warns, origins, off, tok = _sample_catalog()
    iss_rec = cat[SatelliteCategory.ISS][0]
    deb_rec = cat[SatelliteCategory.DEBRIS][0]

    def _make_batch_events(prefix: str, count: int):
        evs = []
        for idx in range(count):
            obj_a = ConjunctionObjectState(
                norad_cat_id=iss_rec.norad_cat_id,
                object_name=iss_rec.object_name,
                category=SatelliteCategory.ISS,
                orbital_epoch_utc=BASE_TIME.isoformat(),
                retrieved_at_utc=BASE_TIME,
                orbital_element_age_at_tca_seconds=3600.0,
                data_source_status="live",
                freshness=DataFreshness.FRESH,
                position_gcrs_km=CartesianPosition(x_km=7000.0, y_km=0.0, z_km=0.0),
                velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=7.5, vz_km_s=0.0, speed_km_s=7.5),
            )
            obj_b = ConjunctionObjectState(
                norad_cat_id=deb_rec.norad_cat_id,
                object_name=deb_rec.object_name,
                category=SatelliteCategory.DEBRIS,
                orbital_epoch_utc=BASE_TIME.isoformat(),
                retrieved_at_utc=BASE_TIME,
                orbital_element_age_at_tca_seconds=3600.0,
                data_source_status="live",
                freshness=DataFreshness.FRESH,
                position_gcrs_km=CartesianPosition(x_km=7001.0, y_km=0.0, z_km=0.0),
                velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=-7.5, vz_km_s=0.0, speed_km_s=7.5),
            )
            evs.append(
                ConjunctionEvent(
                    event_id=f"{prefix}_{idx}",
                    dataset_id="ds_rehydrate",
                    object_a=obj_a,
                    object_b=obj_b,
                    tca_utc=BASE_TIME + timedelta(hours=1, seconds=idx),
                    time_until_tca_seconds=3600.0 + idx,
                    has_passed=False,
                    minimum_separation_km=1.0 + idx * 0.001,
                    relative_speed_km_s=15.0,
                    relative_position_gcrs_km=CartesianPosition(x_km=1.0, y_km=0.0, z_km=0.0),
                    relative_velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=-15.0, vz_km_s=0.0, speed_km_s=15.0),
                    achieved_tolerance_seconds=0.005,
                    is_boundary_constrained=False,
                    refinement_status="converged",
                )
            )
        return evs

    job_ids = []
    with patch(
        "app.services.collision_job_service.satellite_service.capture_dataset_snapshot_with_token",
        return_value=(cat, warns, origins, off, tok),
    ):
        for idx, (horizon, count) in enumerate([(10.0, 900), (11.0, 900), (12.0, 900)]):
            batch_evs = _make_batch_events(f"job{idx}", count)
            def _core(*args, _evs=batch_evs, **kwargs):
                base = _fake_screen_response(dataset_id="ds_rehydrate")
                summary = base.summary.model_copy(
                    update={"returned_events": len(_evs), "retained_events": len(_evs), "total_events_detected": len(_evs)}
                )
                return summary, _evs, False
            with patch("app.services.collision_job_service.collision_service._run_screening_core", side_effect=_core):
                resp = Response()
                sub = collision_router.submit_collision_job(
                    CollisionJobSubmitRequest(start_time=BASE_TIME, horizon_hours=horizon, limit=1000),
                    resp,
                    x_kessler_session_id="sess_rehyd",
                )
                assert _wait_until(
                    lambda jid=sub.job_id: collision_router.get_collision_job_status(jid, x_kessler_session_id="sess_rehyd").status == CollisionJobStatus.COMPLETED
                )
                job_ids.append(sub.job_id)

    # 3 * 900 = 2700 > 2048 evicted Job 0's earliest events from global store;
    # fetching Job 0's result rehydrates its retained evidence automatically!
    res0 = collision_router.get_collision_job_result(job_ids[0], x_kessler_session_id="sess_rehyd")
    assert len(res0.events) == 900
    risk_resp = risk_router.assess_risk(
        PublicRiskAssessRequest(
            conjunction_event_ids=[ev.event_id for ev in res0.events[:100]],
            reference_time_utc=BASE_TIME,
        )
    )
    assert risk_resp.summary.total_assessed == 100


def test_strict_refinement_and_candidate_budget_zero_overshoot():
    cat, _, origins, _, _ = _sample_catalog()
    recs = cat[SatelliteCategory.ISS] + cat[SatelliteCategory.DEBRIS]
    pairs = [(0, 1), (0, 2)]
    t0 = BASE_TIME
    coarse_times = [t0 + timedelta(seconds=120 * k) for k in range(4)]

    def _linear_eval(obj_idx: int, times):
        n = len(times)
        pos = np.zeros((n, 3), dtype=np.float64)
        vel = np.zeros((n, 3), dtype=np.float64)
        mask = np.ones(n, dtype=bool)
        for k, dt in enumerate(times):
            s = (dt - t0).total_seconds()
            if obj_idx == 0:
                pos[k] = [7000.0, s * 1.0, 0.0]
                vel[k] = [0.0, 1.0, 0.0]
            else:
                pos[k] = [7000.5, 100.0 - s * 1.0, 0.0]
                vel[k] = [0.0, -1.0, 0.0]
        return pos, vel, mask

    candidates = [(0, 0, 0, False), (1, 1, 0, False), (0, 2, 0, False)]
    for cap in (0, 1, 20, 50):
        diag_extra = {}
        with patch.object(collision_service, "COLLISION_MAX_REFINEMENT_EVALS_PER_SCREENING", cap):
            _, _, unres, _, _, _ = collision_service._refine_candidate_intervals(
                candidates,
                pairs,
                recs,
                coarse_times,
                _linear_eval,
                15.0,
                "ds_budget",
                t0,
                origins,
                time.monotonic() + 10.0,
                diag_extra=diag_extra,
            )
        assert diag_extra["refinement_evals_used"] <= cap
        assert unres >= 1


def test_time_ordered_refinement_and_strict_budget_zero_overshoot():
    cat, _, origins, _, _ = _sample_catalog()
    recs = cat[SatelliteCategory.ISS] + cat[SatelliteCategory.DEBRIS]
    pairs = [(0, 1), (0, 2)]
    t0 = BASE_TIME
    coarse_times = [t0 + timedelta(seconds=120 * k) for k in range(4)]

    def _eval(obj_idx: int, times):
        n = len(times)
        pos = np.zeros((n, 3), dtype=np.float64)
        vel = np.zeros((n, 3), dtype=np.float64)
        mask = np.ones(n, dtype=bool)
        for k, dt in enumerate(times):
            s = (dt - t0).total_seconds()
            if obj_idx == 0:
                pos[k] = [7000.0, s * 1.0, 0.0]
                vel[k] = [0.0, 1.0, 0.0]
            elif obj_idx == 1:
                pos[k] = [7050.0, s * 1.0, 0.0]
                vel[k] = [0.0, 1.0, 0.0]
            else:
                pos[k] = [7000.5, 600.0 - s * 1.0, 0.0]
                vel[k] = [0.0, -1.0, 0.0]
        return pos, vel, mask

    candidates = [(0, 0, 0, False), (1, 2, 0, False)]
    diag_full = {}
    evs_full, _, _, _, _, _ = collision_service._refine_candidate_intervals(
        candidates, pairs, recs, coarse_times, _eval, 15.0, "ds_full", t0, origins, time.monotonic() + 10.0,
        diag_extra=diag_full,
    )
    assert len(evs_full) >= 1
    assert evs_full[0].minimum_separation_km == pytest.approx(0.5, abs=1e-4)

    for cap in (0, 1, 20, 50, diag_full["refinement_evals_used"] - 1):
        diag_tight = {}
        with patch.object(collision_service, "COLLISION_MAX_REFINEMENT_EVALS_PER_SCREENING", cap):
            collision_service._refine_candidate_intervals(
                candidates, pairs, recs, coarse_times, _eval, 15.0, "ds_tight", t0, origins, time.monotonic() + 10.0,
                diag_extra=diag_tight,
            )
        assert diag_tight["refinement_evals_used"] <= cap
