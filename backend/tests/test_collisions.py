import json
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pytest

os.environ["KESSLER_SKIP_PRELOAD"] = "1"

from fastapi.testclient import TestClient
from app.main import app
from app.models.collision import ScreeningCompleteness, ScreeningMode
from app.models.satellite import SatelliteCategory, SatelliteRecord
from app.services import collision_service, orbit_service, satellite_service
from app.services.collision_service import ScreeningOverloadError
from app.services.orbit_service import InvalidParametersError
from tests.test_satellites import DEBRIS_CSV, OMM_CSV_HEADER, SAMPLE_CSV, STARLINK_CSV

client = TestClient(app, raise_server_exceptions=False)
BASE_TIME = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)


def _mock_fetch_all(url: str) -> str:
    if "CATNR=25544" in url:
        return SAMPLE_CSV
    if "GROUP=starlink" in url:
        return STARLINK_CSV
    if "GROUP=cosmos-2251-debris" in url or "NAME=COSMOS" in url:
        return DEBRIS_CSV
    return ""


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


def _make_analytical_evaluator(fns):
    def _eval(obj_idx: int, times):
        n = len(times)
        pos = np.zeros((n, 3), dtype=np.float64)
        vel = np.zeros((n, 3), dtype=np.float64)
        mask = np.ones(n, dtype=bool)
        fn = fns[obj_idx]
        for k, dt in enumerate(times):
            t_sec = (dt - BASE_TIME).total_seconds()
            p, v, ok = fn(t_sec)
            pos[k] = p
            vel[k] = v
            mask[k] = ok
        return pos, vel, mask

    return _eval


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path):
    with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(tmp_path / "collisions_test.db")):
        satellite_service.reset_cache()
        orbit_service.clear_satellite_cache()
        collision_service.clear_collision_cache()
        collision_service.ensure_collision_executor()
        yield
        satellite_service.reset_cache()
        orbit_service.clear_satellite_cache()
        collision_service.clear_collision_cache()
        collision_service.ensure_collision_executor()


class TestMathematicalCorrectness:
    def test_head_on_and_between_sample_encounter(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_B"),
        ]
        t_star = 95.37
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0 + 7.5 * (t - t_star), 0.0, 0.0]), np.array([7.5, 0.0, 0.0]), True),
            lambda t: (np.array([7000.0 - 7.5 * (t - t_star), 2.5, 0.0]), np.array([-7.5, 0.0, 0.0]), True),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=0.1,
                step_seconds=60,
                threshold_km=10.0,
                category_filter="iss",
                evaluator=evaluator,
            )
        assert res.summary.completeness == ScreeningCompleteness.COMPLETE
        assert res.summary.total_events_detected == 1
        ev = res.events[0]
        assert abs((ev.tca_utc - (BASE_TIME + timedelta(seconds=t_star))).total_seconds()) <= 0.1
        assert math.isclose(ev.minimum_separation_km, 2.5, abs_tol=1e-3)
        assert math.isclose(ev.relative_speed_km_s, 15.0, abs_tol=1e-6)
        assert math.isclose(ev.relative_position_gcrs_km.y_km, 2.5, abs_tol=1e-3)
        assert math.isclose(ev.relative_velocity_gcrs_km_s.vx_km_s, -15.0, abs_tol=1e-6)

    def test_perpendicular_crossing_at_exact_coarse_timestamp_and_zero_separation(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_B"),
        ]
        t_star = 120.0
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0 + 7.0 * (t - t_star), 0.0, 0.0]), np.array([7.0, 0.0, 0.0]), True),
            lambda t: (np.array([7000.0, 7.0 * (t - t_star), 0.0]), np.array([0.0, 7.0, 0.0]), True),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=0.1,
                step_seconds=60,
                threshold_km=5.0,
                evaluator=evaluator,
            )
        assert res.summary.total_events_detected == 1
        ev = res.events[0]
        assert abs((ev.tca_utc - (BASE_TIME + timedelta(seconds=t_star))).total_seconds()) <= 0.1
        assert ev.minimum_separation_km <= 0.5
        assert math.isclose(ev.relative_speed_km_s, math.sqrt(98.0), abs_tol=1e-6)

    def test_parallel_zero_relative_velocity_and_nearly_identical_velocities(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_B"),
            _make_record(10003, SatelliteCategory.DEBRIS, "OBJ_C"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 7.5 * t, 0.0]), np.array([0.0, 7.5, 0.0]), True),
            lambda t: (np.array([7003.0, 7.5 * t, 0.0]), np.array([0.0, 7.5, 0.0]), True),
            lambda t: (np.array([7010.0, 7.501 * t, 0.0]), np.array([0.0, 7.501, 0.0]), True),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1], recs[2]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=0.05,
                step_seconds=60,
                threshold_km=12.0,
                evaluator=evaluator,
            )
        assert res.summary.total_events_detected >= 2
        flat_events = [e for e in res.events if e.object_b.norad_cat_id == 10002]
        assert len(flat_events) == 1
        assert flat_events[0].refinement_status == "flat_minimum"
        assert math.isclose(flat_events[0].minimum_separation_km, 3.0, abs_tol=1e-6)
        assert flat_events[0].relative_speed_km_s == 0.0

    def test_moving_apart_and_boundary_minima_and_threshold_edges(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_START"),
            _make_record(10003, SatelliteCategory.DEBRIS, "OBJ_END"),
            _make_record(10004, SatelliteCategory.DEBRIS, "OBJ_OUTSIDE"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (np.array([7004.0 + 0.5 * t, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]), True),
            lambda t: (np.array([7185.0 - 0.5 * t, 0.0, 0.0]), np.array([-0.5, 0.0, 0.0]), True),
            lambda t: (np.array([7010.001, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: recs[1:]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=0.1,
                step_seconds=60,
                threshold_km=10.0,
                category_filter="iss",
                evaluator=evaluator,
            )
        ids_b = {e.object_b.norad_cat_id for e in res.events}
        assert 10002 in ids_b
        assert 10003 in ids_b
        assert 10004 not in ids_b
        for ev in res.events:
            assert ev.is_boundary_constrained is True

    def test_curved_trajectory_and_multiple_minima_and_window_boundary(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_CURVED"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (
                np.array([7000.0 + 18.0 - 16.0 * math.sin(math.pi * t / 40.0) ** 2, 0.0, 0.0]),
                np.array([-16.0 * (math.pi / 40.0) * math.sin(2.0 * math.pi * t / 40.0), 0.0, 0.0]),
                True,
            ),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=0.025,
                step_seconds=30,
                threshold_km=5.0,
                evaluator=evaluator,
            )
        assert res.summary.total_events_detected == 2
        tca_offsets = sorted((e.tca_utc - BASE_TIME).total_seconds() for e in res.events)
        assert abs(tca_offsets[0] - 20.0) <= 0.1
        assert abs(tca_offsets[1] - 60.0) <= 0.1

    def test_invalid_intermediate_state_and_budget_exhaustion(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_B"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (
                np.array([7002.0, 0.0, 0.0]),
                np.array([0.0, 0.0, 0.0]),
                not (20.0 <= t <= 40.0),
            ),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            with patch.object(collision_service, "COLLISION_MAX_REFINEMENT_EVALS_PER_SCREENING", 5):
                res = collision_service.screen_collisions(
                    mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                    start_time=BASE_TIME,
                    horizon_hours=0.05,
                    step_seconds=60,
                    threshold_km=10.0,
                    evaluator=evaluator,
                )
        assert res.summary.completeness == ScreeningCompleteness.PARTIAL
        assert res.summary.unresolved_intervals >= 1
        assert res.summary.partially_screened_pairs == 1


class TestScreeningIntegrationAndAPI:
    def test_all_four_screening_modes_and_pair_counts(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r_sd = client.get("/api/collisions/screen?mode=satellites_vs_debris&start_time=2024-06-15T12:00:00Z&horizon_hours=1")
            r_ss = client.get("/api/collisions/screen?mode=satellites_vs_satellites&start_time=2024-06-15T12:00:00Z&horizon_hours=1")
            r_sa = client.get("/api/collisions/satellite/25544?start_time=2024-06-15T12:00:00Z&horizon_hours=1")
            r_all = client.get("/api/collisions/screen?mode=all_pairs&start_time=2024-06-15T12:00:00Z&horizon_hours=1")

        assert r_sd.status_code == 200
        assert r_sd.json()["summary"]["eligible_pairs"] == 2
        assert r_ss.status_code == 200
        assert r_ss.json()["summary"]["eligible_pairs"] == 1
        assert r_sa.status_code == 200
        assert r_sa.json()["summary"]["eligible_pairs"] == 2
        assert r_all.status_code == 200
        assert r_all.json()["summary"]["eligible_pairs"] == 3
        json.dumps(r_all.json(), allow_nan=False)

    def test_incompatible_filters_and_validation_and_workload_rejection(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r_bad_mode = client.get("/api/collisions/screen?mode=satellites_vs_debris&category=debris")
            r_bad_target = client.get("/api/collisions/screen?mode=all_pairs&target_norad_id=25544")
            r_naive = client.get("/api/collisions/screen?start_time=2024-06-15T12:00:00")
            with patch.object(collision_service, "COLLISION_MAX_PAIRS", 1):
                r_workload = client.get("/api/collisions/screen?mode=all_pairs&start_time=2024-06-15T12:00:00Z")

        assert r_bad_mode.status_code == 422
        assert r_bad_target.status_code == 422
        assert r_naive.status_code == 422
        assert r_workload.status_code == 422

    def test_404_vs_503_and_summary_endpoint_semantics(self):
        s_empty = client.get("/api/collisions/summary")
        assert s_empty.status_code == 200
        assert s_empty.json()["has_completed_screening"] is False

        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r_404 = client.get("/api/collisions/satellite/9999999?start_time=2024-06-15T12:00:00Z&horizon_hours=1")
            r_ok = client.get("/api/collisions/screen?mode=all_pairs&start_time=2024-06-15T12:00:00Z&horizon_hours=1")
        assert r_404.status_code == 404
        assert r_ok.status_code == 200

        s_ready = client.get("/api/collisions/summary")
        assert s_ready.status_code == 200
        assert s_ready.json()["has_completed_screening"] is True
        assert s_ready.json()["summary"]["screening_id"] == r_ok.json()["summary"]["screening_id"]

    def test_cache_reuse_invalidation_concurrent_dedup_and_offline_mode(self, tmp_path):
        db_file = tmp_path / "offline_screen.db"
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_file)):
            with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
                satellite_service.get_all_satellites()

            with patch.object(satellite_service, "KESSLER_OFFLINE_MODE", True):
                with patch.object(orbit_service, "KESSLER_DEMO_REFERENCE_TIME", BASE_TIME):
                    with patch("app.services.satellite_service._fetch_csv", side_effect=AssertionError("Network disabled")):
                        with ThreadPoolExecutor(max_workers=4) as pool:
                            responses = list(
                                pool.map(
                                    lambda _: client.get("/api/collisions/screen?horizon_hours=1"),
                                    range(4),
                                )
                            )
                        assert all(r.status_code == 200 for r in responses)
                        r_cached = client.get("/api/collisions/screen?horizon_hours=1")
                        assert r_cached.status_code == 200
                        assert r_cached.json()["summary"]["served_from_cache"] is True
                        assert r_cached.json()["summary"]["offline_mode"] is True
                        assert r_cached.json()["summary"]["reference_time_mode"] == "fixed_demo"

    def test_overload_returns_429_with_retry_after(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            with patch.object(collision_service._capacity_semaphore, "acquire", return_value=False):
                r429 = client.get("/api/collisions/screen?start_time=2024-06-15T12:00:00Z")
        assert r429.status_code == 429
        assert r429.headers.get("Retry-After") == "5"

    def test_result_truncation_and_dataset_invalidation(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_B"),
            _make_record(10003, SatelliteCategory.DEBRIS, "OBJ_C"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (np.array([7001.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (np.array([7002.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: recs[1:]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=0.05,
                step_seconds=60,
                threshold_km=5.0,
                limit=1,
                evaluator=evaluator,
            )
        assert res.summary.total_events_detected == 2
        assert res.summary.returned_events == 1
        assert res.summary.is_truncated is True

    def test_distinct_minima_under_one_second_preserved(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_B"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (
                np.array([7000.0 + 1.0 + 3.0 * ((t - 10.0) * (t - 10.6)) ** 2, 0.0, 0.0]),
                np.array([6.0 * ((t - 10.0) * (t - 10.6)) * (2.0 * t - 20.6), 0.0, 0.0]),
                True,
            ),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=0.01,
                step_seconds=10,
                threshold_km=5.0,
                evaluator=evaluator,
            )
        assert res.summary.total_events_detected == 2
        offsets = sorted((e.tca_utc - BASE_TIME).total_seconds() for e in res.events)
        assert abs(offsets[0] - 10.0) <= 0.1
        assert abs(offsets[1] - 10.6) <= 0.1

    def test_candidate_budget_exhaustion_reconciles_unprocessed_pairs(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_B"),
            _make_record(10003, SatelliteCategory.DEBRIS, "OBJ_C"),
            _make_record(10004, SatelliteCategory.DEBRIS, "OBJ_D"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (np.array([7001.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (np.array([7002.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (np.array([7003.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: recs[1:]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            with patch.object(collision_service, "COLLISION_MAX_CANDIDATE_INTERVALS", 1):
                res = collision_service.screen_collisions(
                    mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                    start_time=BASE_TIME,
                    horizon_hours=0.05,
                    step_seconds=60,
                    threshold_km=10.0,
                    evaluator=evaluator,
                )
        s = res.summary
        assert s.completeness == ScreeningCompleteness.PARTIAL
        assert s.unprocessed_pairs >= 1
        assert s.unexamined_intervals >= 1
        assert (s.fully_screened_pairs + s.partially_screened_pairs + s.unprocessed_pairs + s.skipped_pairs) == s.eligible_pairs

    def test_memory_budget_rejection_and_internal_storage_cap(self):
        recs = [
            _make_record(10001, SatelliteCategory.ISS, "OBJ_A"),
            _make_record(10002, SatelliteCategory.DEBRIS, "OBJ_B"),
            _make_record(10003, SatelliteCategory.DEBRIS, "OBJ_C"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (np.array([7001.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (np.array([7002.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: recs[1:]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            with patch.object(collision_service, "COLLISION_MAX_TEMP_MEMORY_MB", 0.0001):
                with pytest.raises(InvalidParametersError):
                    collision_service.screen_collisions(
                        mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                        start_time=BASE_TIME,
                        horizon_hours=0.05,
                        step_seconds=60,
                        evaluator=evaluator,
                    )
            with patch.object(collision_service, "COLLISION_MAX_STORED_EVENTS", 1):
                res = collision_service.screen_collisions(
                    mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                    start_time=BASE_TIME,
                    horizon_hours=0.05,
                    step_seconds=60,
                    threshold_km=5.0,
                    limit=10,
                    evaluator=evaluator,
                )
        assert res.summary.total_events_detected == 2
        assert res.summary.retained_events == 1
        assert res.summary.returned_events == 1
        assert res.summary.is_count_incomplete is True

    def test_per_object_source_metadata_and_scoped_summary(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        satellite_service._cache[SatelliteCategory.ISS].data_origin = satellite_service.DataSourceStatus.PERSISTED
        satellite_service._cache[SatelliteCategory.DEBRIS].data_origin = satellite_service.DataSourceStatus.DEMONSTRATION
        recs_a = satellite_service._cache[SatelliteCategory.ISS].records[0]
        recs_b = satellite_service._cache[SatelliteCategory.DEBRIS].records[0]
        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            lambda t: (np.array([7001.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs_a], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs_b]},
            {c: [] for c in SatelliteCategory},
            {
                SatelliteCategory.ISS: satellite_service.DataSourceStatus.PERSISTED,
                SatelliteCategory.STARLINK: satellite_service.DataSourceStatus.UNAVAILABLE,
                SatelliteCategory.DEBRIS: satellite_service.DataSourceStatus.DEMONSTRATION,
            },
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=0.05,
                step_seconds=60,
                threshold_km=5.0,
                evaluator=evaluator,
            )
        assert res.events[0].object_a.data_source_status == "persisted"
        assert res.events[0].object_b.data_source_status == "demonstration"

        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r_ss = client.get("/api/collisions/screen?mode=satellites_vs_satellites&start_time=2024-06-15T12:00:00Z&horizon_hours=1")
            assert r_ss.status_code == 200
            satellite_service._cache[SatelliteCategory.DEBRIS].records = []
            s1 = client.get("/api/collisions/summary").json()
            assert s1["is_based_on_older_dataset"] is False
            satellite_service._cache[SatelliteCategory.ISS].records = []
            s2 = client.get("/api/collisions/summary").json()
            assert s2["is_based_on_older_dataset"] is True

    def test_timeout_preserves_permit_and_inflight_and_lifespan_restart(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        started = threading.Event()
        release = threading.Event()

        def slow_core(*args, **kwargs):
            started.set()
            release.wait(timeout=5.0)
            return (
                collision_service.ScreeningSummary(
                    screening_id="slow1",
                    dataset_id="ds1",
                    screening_mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                    start_time_utc=BASE_TIME,
                    end_time_utc=BASE_TIME + timedelta(hours=1),
                    generated_at_utc=BASE_TIME,
                    evaluation_reference_time_utc=BASE_TIME,
                    horizon_hours=1.0,
                    coarse_step_seconds=60,
                    threshold_km=15.0,
                    result_limit=100,
                    available_objects=2,
                    selected_objects=2,
                    filtered_out_objects=0,
                    eligible_pairs=1,
                    fully_screened_pairs=1,
                    partially_screened_pairs=0,
                    skipped_pairs=0,
                    failed_objects=0,
                    failed_propagation_samples=0,
                    candidate_intervals=0,
                    subdivided_intervals=0,
                    unresolved_intervals=0,
                    refinement_failures=0,
                    total_events_detected=0,
                    retained_events=0,
                    returned_events=0,
                    is_truncated=False,
                    computation_time_ms=10.0,
                    data_source_status="live",
                    freshness=satellite_service.DataFreshness.FRESH,
                    offline_mode=False,
                    reference_time_mode="explicit",
                    completeness=ScreeningCompleteness.COMPLETE,
                ),
                [],
                True,
            )

        with patch.object(collision_service, "_run_screening_core", side_effect=slow_core):
            with patch.object(collision_service, "COLLISION_SCREENING_TIMEOUT_SECONDS", -4.9):
                with pytest.raises(ScreeningOverloadError):
                    collision_service.screen_collisions(
                        mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                        start_time=BASE_TIME,
                        horizon_hours=1.0,
                    )
        assert started.is_set()
        assert len(collision_service._inflight_futures) == 1
        release.set()
        time.sleep(0.2)
        assert len(collision_service._inflight_futures) == 0

        with TestClient(app) as c1:
            assert c1.get("/").status_code == 200
        with TestClient(app) as c2:
            assert c2.get("/").status_code == 200

    def test_independent_sgp4_reference_comparison(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                step_seconds=60,
                threshold_km=100.0,
            )
        assert res.summary.completeness == ScreeningCompleteness.COMPLETE
        recs = [
            satellite_service.get_satellite_by_norad_id(25544),
            satellite_service.get_satellite_by_norad_id(44713),
            satellite_service.get_satellite_by_norad_id(34454),
        ]
        grid_1s = orbit_service.generate_trajectory_timestamps(BASE_TIME, duration_hours=1.0, step_seconds=10)
        batch_ref = orbit_service.propagate_batch(recs, grid_1s)
        for sat_i in (0, 1):
            r_diff = batch_ref.positions_km[2] - batch_ref.positions_km[sat_i]
            min_ref_km = float(np.min(np.linalg.norm(r_diff, axis=1)))
            if min_ref_km <= 99.0:
                matched = [
                    e for e in res.events
                    if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {recs[sat_i].norad_cat_id, 34454}
                ]
                assert len(matched) >= 1
                assert matched[0].minimum_separation_km <= min_ref_km + 1e-6

    def test_radial_envelope_preserves_between_sample_radial_extremum(self):
        recs = [
            _make_record(71001, SatelliteCategory.ISS, "SHELL-A"),
            _make_record(71002, SatelliteCategory.DEBRIS, "SHELL-B"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (
                np.array([7000.0, 0.0, 0.0]),
                np.array([0.0, 0.0, 0.0]),
                True,
            ),
            lambda t: (
                np.array([7020.0 - 19.5 * math.sin(math.pi * t / 60.0), 0.0, 0.0]),
                np.array([-19.5 * (math.pi / 60.0) * math.cos(math.pi * t / 60.0), 0.0, 0.0]),
                True,
            ),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.LIVE for c in SatelliteCategory},
            False,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=60.0 / 3600.0,
                step_seconds=60,
                threshold_km=5.0,
                evaluator=evaluator,
            )
        assert res.summary.total_events_detected == 1
        assert abs(res.events[0].minimum_separation_km - 0.5) < 1e-2

    def test_non_orbital_trajectories_not_unsafely_rejected(self):
        recs = [
            _make_record(72001, SatelliteCategory.ISS, "SUB-A"),
            _make_record(72002, SatelliteCategory.DEBRIS, "SUB-B"),
        ]
        evaluator = _make_analytical_evaluator([
            lambda t: (
                np.array([5000.0, 0.0, 0.0]),
                np.array([0.0, 0.0, 0.0]),
                True,
            ),
            lambda t: (
                np.array([5030.0 - 29.0 * math.sin(math.pi * t / 60.0), 0.0, 0.0]),
                np.array([-29.0 * (math.pi / 60.0) * math.cos(math.pi * t / 60.0), 0.0, 0.0]),
                True,
            ),
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.LIVE for c in SatelliteCategory},
            False,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=60.0 / 3600.0,
                step_seconds=60,
                threshold_km=5.0,
                evaluator=evaluator,
            )
        assert res.summary.total_events_detected == 1
        assert abs(res.events[0].minimum_separation_km - 1.0) < 1e-2

    def test_dense_sgp4_all_pairs_no_missed_events(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=0.5,
                step_seconds=60,
                threshold_km=50.0,
            )
        assert res.summary.completeness == ScreeningCompleteness.COMPLETE
        records_by_cat, _, _, _ = satellite_service.capture_dataset_snapshot()
        sats = records_by_cat[SatelliteCategory.ISS] + records_by_cat[SatelliteCategory.STARLINK]
        debs = records_by_cat[SatelliteCategory.DEBRIS]
        all_recs = sats + debs
        grid_dense = orbit_service.generate_trajectory_timestamps(BASE_TIME, duration_hours=0.5, step_seconds=10)
        batch_ref = orbit_service.propagate_batch(all_recs, grid_dense)
        detected_pairs = {
            frozenset((e.object_a.norad_cat_id, e.object_b.norad_cat_id)): e.minimum_separation_km
            for e in res.events
        }
        for si in range(len(sats)):
            for di in range(len(debs)):
                r_diff = batch_ref.positions_km[len(sats) + di] - batch_ref.positions_km[si]
                min_ref_km = float(np.min(np.linalg.norm(r_diff, axis=1)))
                if min_ref_km <= 49.0:
                    key = frozenset((sats[si].norad_cat_id, debs[di].norad_cat_id))
                    assert key in detected_pairs
                    assert detected_pairs[key] <= min_ref_km + 1e-6


class TestAtomicSingleFlightConcurrency:
    def _dummy_summary(self, screening_id: str = "s1", horizon_hours: float = 1.0):
        return collision_service.ScreeningSummary(
            screening_id=screening_id,
            dataset_id="ds1",
            screening_mode=ScreeningMode.SATELLITES_VS_SATELLITES,
            start_time_utc=BASE_TIME,
            end_time_utc=BASE_TIME + timedelta(hours=horizon_hours),
            generated_at_utc=BASE_TIME,
            evaluation_reference_time_utc=BASE_TIME,
            horizon_hours=horizon_hours,
            coarse_step_seconds=60,
            threshold_km=15.0,
            result_limit=100,
            available_objects=2,
            selected_objects=2,
            filtered_out_objects=0,
            eligible_pairs=1,
            fully_screened_pairs=1,
            partially_screened_pairs=0,
            skipped_pairs=0,
            failed_objects=0,
            failed_propagation_samples=0,
            candidate_intervals=0,
            subdivided_intervals=0,
            unresolved_intervals=0,
            refinement_failures=0,
            total_events_detected=0,
            retained_events=0,
            returned_events=0,
            is_truncated=False,
            computation_time_ms=5.0,
            data_source_status="live",
            freshness=satellite_service.DataFreshness.FRESH,
            offline_mode=False,
            reference_time_mode="explicit",
            completeness=ScreeningCompleteness.COMPLETE,
        )

    def test_concurrent_equivalent_requests_execute_exactly_once(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        call_count = 0
        count_lock = threading.Lock()
        started = threading.Event()
        release = threading.Event()
        barrier = threading.Barrier(4)

        def slow_core(*args, **kwargs):
            nonlocal call_count
            with count_lock:
                call_count += 1
            started.set()
            release.wait(timeout=5.0)
            return (self._dummy_summary("singleflight"), [], True)

        def worker():
            barrier.wait(timeout=5.0)
            return collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
            )

        with patch.object(collision_service, "_run_screening_core", side_effect=slow_core):
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(worker) for _ in range(4)]
                assert started.wait(timeout=5.0)
                time.sleep(0.05)
                release.set()
                results = [f.result(timeout=5.0) for f in futures]

        assert call_count == 1
        assert sum(1 for r in results if not r.summary.served_from_cache) == 1
        assert sum(1 for r in results if r.summary.served_from_cache) == 3
        assert len(collision_service._inflight_futures) == 0

    def test_immediate_worker_completion_during_registration(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        call_count = 0
        count_lock = threading.Lock()
        barrier = threading.Barrier(4)

        def fast_core(*args, **kwargs):
            nonlocal call_count
            with count_lock:
                call_count += 1
            return (self._dummy_summary("fast"), [], True)

        def worker():
            barrier.wait(timeout=5.0)
            return collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
            )

        with patch.object(collision_service, "_run_screening_core", side_effect=fast_core):
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(worker) for _ in range(4)]
                results = [f.result(timeout=5.0) for f in futures]

        assert len(results) == 4
        assert call_count >= 1
        assert len(collision_service._inflight_futures) == 0

    def test_worker_exception_and_caller_timeout_cleanup(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        started = threading.Event()
        release = threading.Event()

        def failing_core(*args, **kwargs):
            started.set()
            release.wait(timeout=5.0)
            raise RuntimeError("boom")

        def waiter():
            return collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
            )

        with patch.object(collision_service, "_run_screening_core", side_effect=failing_core):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(waiter)
                assert started.wait(timeout=5.0)
                f2 = pool.submit(waiter)
                time.sleep(0.05)
                release.set()
                with pytest.raises(RuntimeError, match="boom"):
                    f1.result(timeout=5.0)
                with pytest.raises(RuntimeError, match="boom"):
                    f2.result(timeout=5.0)

        assert len(collision_service._inflight_futures) == 0

        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            ok_res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
            )
        assert ok_res.summary.completeness == ScreeningCompleteness.COMPLETE

    def test_executor_submit_failure_cleans_up_slot_and_permit(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        class BrokenExecutor:
            def submit(self, *args, **kwargs):
                raise RuntimeError("submit failed")

        with patch.object(collision_service, "_get_active_executor", return_value=BrokenExecutor()):
            with pytest.raises(RuntimeError, match="submit failed"):
                collision_service.screen_collisions(
                    mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                    start_time=BASE_TIME,
                    horizon_hours=1.0,
                )

        assert len(collision_service._inflight_futures) == 0

        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
            )
        assert res.summary.completeness == ScreeningCompleteness.COMPLETE

    def test_concurrent_different_keys_and_shutdown_reinit(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                collision_service.screen_collisions,
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=0.5,
            )
            f2 = pool.submit(
                collision_service.screen_collisions,
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
            )
            r1 = f1.result(timeout=10.0)
            r2 = f2.result(timeout=10.0)

        assert r1.summary.horizon_hours == 0.5
        assert r2.summary.horizon_hours == 1.0
        assert len(collision_service._inflight_futures) == 0

        collision_service.shutdown_collision_executor()
        with pytest.raises(ScreeningOverloadError):
            collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=2.0,
            )

        collision_service.ensure_collision_executor()
        res = collision_service.screen_collisions(
            mode=ScreeningMode.SATELLITES_VS_SATELLITES,
            start_time=BASE_TIME,
            horizon_hours=2.0,
        )
        assert res.summary.completeness == ScreeningCompleteness.COMPLETE


class TestIndependentNumericalValidation:
    def test_high_relative_speed_and_seeded_analytical_encounters(self):
        rng = random.Random(42)
        for case_idx in range(10):
            t_star = rng.uniform(5.0, 55.0)
            d_star = rng.uniform(0.05, 8.0)
            v_rel_x = rng.uniform(6.0, 15.0)
            recs = [
                _make_record(81000 + case_idx * 2, SatelliteCategory.ISS, f"RA-{case_idx}"),
                _make_record(81001 + case_idx * 2, SatelliteCategory.DEBRIS, f"RB-{case_idx}"),
            ]
            evaluator = _make_analytical_evaluator([
                lambda t, ts=t_star, vx=0.5 * v_rel_x: (
                    np.array([7000.0 + vx * (t - ts), 0.0, 0.0]),
                    np.array([vx, 0.0, 0.0]),
                    True,
                ),
                lambda t, ts=t_star, ds=d_star, vx=0.5 * v_rel_x: (
                    np.array([7000.0 - vx * (t - ts), ds, 0.0]),
                    np.array([-vx, 0.0, 0.0]),
                    True,
                ),
            ])
            with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
                {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1]]},
                {c: [] for c in SatelliteCategory},
                {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
                True,
            )):
                res = collision_service.screen_collisions(
                    mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                    category_filter="iss",
                    start_time=BASE_TIME,
                    horizon_hours=60.0 / 3600.0,
                    step_seconds=60,
                    threshold_km=10.0,
                    evaluator=evaluator,
                )
            assert res.summary.completeness == ScreeningCompleteness.COMPLETE
            assert res.summary.total_events_detected == 1
            ev = res.events[0]
            assert abs((ev.tca_utc - BASE_TIME).total_seconds() - t_star) <= 0.005
            assert abs(ev.minimum_separation_km - d_star) <= 1e-3

    def test_closely_spaced_distinct_minima_isolated(self):
        recs = [
            _make_record(82001, SatelliteCategory.ISS, "DOUBLE-A"),
            _make_record(82002, SatelliteCategory.DEBRIS, "DOUBLE-B"),
        ]

        def b_fn(t: float):
            u = t - 30.0
            y = 1.0 + 0.04 * ((u * u - 9.0) ** 2)
            dy = 0.16 * u * (u * u - 9.0)
            return np.array([7000.0, y, 0.0]), np.array([0.0, dy, 0.0]), True

        evaluator = _make_analytical_evaluator([
            lambda t: (np.array([7000.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), True),
            b_fn,
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs[0]], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: [recs[1]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=60.0 / 3600.0,
                step_seconds=60,
                threshold_km=5.0,
                evaluator=evaluator,
            )
        assert res.summary.total_events_detected == 2
        tcas = sorted((e.tca_utc - BASE_TIME).total_seconds() for e in res.events)
        assert abs(tcas[0] - 27.0) <= 0.01
        assert abs(tcas[1] - 33.0) <= 0.01

    def test_multi_resolution_sgp4_consistency_and_strict_json(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            res_60 = collision_service.screen_collisions(
                mode=ScreeningMode.ALL_PAIRS,
                start_time=BASE_TIME,
                horizon_hours=0.5,
                step_seconds=60,
                threshold_km=50.0,
            )
            res_30 = collision_service.screen_collisions(
                mode=ScreeningMode.ALL_PAIRS,
                start_time=BASE_TIME,
                horizon_hours=0.5,
                step_seconds=30,
                threshold_km=50.0,
            )
        assert res_60.summary.completeness == ScreeningCompleteness.COMPLETE
        assert res_30.summary.completeness == ScreeningCompleteness.COMPLETE
        pairs_60 = {
            frozenset((e.object_a.norad_cat_id, e.object_b.norad_cat_id))
            for e in res_60.events
        }
        for ev in res_30.events:
            if ev.minimum_separation_km <= 49.0:
                key = frozenset((ev.object_a.norad_cat_id, ev.object_b.norad_cat_id))
                assert key in pairs_60
        json.dumps(res_60.model_dump(mode="json"), allow_nan=False)


class TestStep3COptimizationAndStress:
    def test_hierarchical_aabb_spatial_path_detects_cross_boundary_encounter(self):
        recs = [_make_record(83000 + i, SatelliteCategory.DEBRIS, f"SP-{i}") for i in range(230)]
        fns = []
        for i in range(230):
            if i == 10:
                fns.append(
                    lambda t: (
                        np.array([-30.0 + 7.0 * (t - 150.0), 7000.0, 0.0]),
                        np.array([7.0, 0.0, 0.0]),
                        True,
                    )
                )
            elif i == 200:
                fns.append(
                    lambda t: (
                        np.array([-30.0 - 7.0 * (t - 150.0), 7000.8, 0.0]),
                        np.array([-7.0, 0.0, 0.0]),
                        True,
                    )
                )
            else:
                z_off = 800.0 + i * 200.0
                fns.append(
                    lambda t, z=z_off: (
                        np.array([7000.0, 0.0, z]),
                        np.array([0.0, 7.5, 0.0]),
                        True,
                    )
                )
        evaluator = _make_analytical_evaluator(fns)
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: recs},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.ALL_PAIRS,
                category_filter="debris",
                start_time=BASE_TIME,
                horizon_hours=300.0 / 3600.0,
                step_seconds=60,
                threshold_km=5.0,
                evaluator=evaluator,
            )
        assert res.summary.eligible_pairs == 26335
        assert res.summary.completeness == ScreeningCompleteness.COMPLETE
        assert res.summary.total_events_detected == 1
        assert abs(res.events[0].minimum_separation_km - 0.8) <= 1e-3

    def test_fast_cache_token_invalidation_and_countdown_update(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r1 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                threshold_km=100.0,
            )
            r2 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                threshold_km=100.0,
            )
        assert r1.summary.served_from_cache is False
        assert r2.summary.served_from_cache is True

        satellite_service._cache[SatelliteCategory.STARLINK].records = []
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r3 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                threshold_km=100.0,
            )
        assert r3.summary.served_from_cache is False

    def test_semaphore_ownership_across_restart_and_clear_cache_mid_flight(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        started = threading.Event()
        release = threading.Event()

        def slow_core(*args, **kwargs):
            started.set()
            release.wait(timeout=5.0)
            return (TestAtomicSingleFlightConcurrency()._dummy_summary("midclear"), [], True)

        with patch.object(collision_service, "_run_screening_core", side_effect=slow_core):
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(
                    collision_service.screen_collisions,
                    mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                    start_time=BASE_TIME,
                    horizon_hours=1.0,
                )
                assert started.wait(timeout=5.0)
                collision_service.clear_collision_cache()
                release.set()
                res = fut.result(timeout=5.0)
                assert res.summary.screening_id == "midclear"

        assert len(collision_service._inflight_futures) == 0
        collision_service.shutdown_collision_executor()
        collision_service.ensure_collision_executor()
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            ok = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
            )
        assert ok.summary.completeness == ScreeningCompleteness.COMPLETE

    def test_cache_clear_mid_flight_preserves_single_flight_and_blocks_stale_cache_write(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        call_count = 0
        count_lock = threading.Lock()
        started = threading.Event()
        release = threading.Event()

        def slow_core(*args, **kwargs):
            nonlocal call_count
            with count_lock:
                call_count += 1
            started.set()
            release.wait(timeout=5.0)
            return (TestAtomicSingleFlightConcurrency()._dummy_summary(f"gen-{call_count}"), [], True)

        with patch.object(collision_service, "_run_screening_core", side_effect=slow_core):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(
                    collision_service.screen_collisions,
                    mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                    start_time=BASE_TIME,
                    horizon_hours=1.0,
                )
                assert started.wait(timeout=5.0)
                collision_service.clear_collision_cache()
                assert len(collision_service._inflight_futures) == 1
                f2 = pool.submit(
                    collision_service.screen_collisions,
                    mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                    start_time=BASE_TIME,
                    horizon_hours=1.0,
                )
                time.sleep(0.05)
                release.set()
                r1 = f1.result(timeout=5.0)
                r2 = f2.result(timeout=5.0)

            assert call_count == 1
            assert r1.summary.screening_id == "gen-1"
            assert r2.summary.screening_id == "gen-1"
            assert len(collision_service._result_cache) == 0
            assert len(collision_service._fast_cache_key_map) == 0
            assert collision_service._latest_completed_summary is None
            assert len(collision_service._inflight_futures) == 0

            r3 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
            )
            assert call_count == 2
            assert r3.summary.screening_id == "gen-2"
            assert len(collision_service._result_cache) == 1

    def test_shutdown_blocks_admission_without_clearing_flag_and_restarts_cleanly(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        started = threading.Event()
        release = threading.Event()

        def active_core(*args, **kwargs):
            started.set()
            cancel_ev = kwargs.get("cancel_event")
            for _ in range(100):
                if release.is_set() or (cancel_ev is not None and cancel_ev.is_set()):
                    break
                time.sleep(0.01)
            return (TestAtomicSingleFlightConcurrency()._dummy_summary("shutdown-active"), [], False)

        with patch.object(collision_service, "_run_screening_core", side_effect=active_core):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_active = pool.submit(
                    collision_service.screen_collisions,
                    mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                    start_time=BASE_TIME,
                    horizon_hours=1.0,
                )
                assert started.wait(timeout=5.0)
                collision_service.shutdown_collision_executor()
                assert collision_service._shutdown_flag.is_set()
                with pytest.raises(ScreeningOverloadError):
                    collision_service.screen_collisions(
                        mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                        start_time=BASE_TIME,
                        horizon_hours=1.0,
                    )
                assert collision_service._shutdown_flag.is_set()
                release.set()
                f_active.result(timeout=5.0)

        collision_service.ensure_collision_executor()
        assert not collision_service._shutdown_flag.is_set()
        res = collision_service.screen_collisions(
            mode=ScreeningMode.SATELLITES_VS_SATELLITES,
            start_time=BASE_TIME,
            horizon_hours=1.0,
        )
        assert res.summary.completeness == ScreeningCompleteness.COMPLETE

    def test_dataset_refresh_and_config_change_invalidate_fast_cache(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r1 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                threshold_km=100.0,
            )
            r2 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                threshold_km=100.0,
            )
        assert r1.summary.served_from_cache is False
        assert r2.summary.served_from_cache is True

        with patch.object(orbit_service, "ORBIT_EPOCH_AGE_WARNING_DAYS", 0.001):
            r_cfg = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                threshold_km=100.0,
            )
            assert r_cfg.summary.served_from_cache is False

        orig_get_iss = satellite_service.get_iss
        mutated = False

        def refresh_during_snapshot():
            nonlocal mutated
            recs, warns = orig_get_iss()
            if not mutated:
                mutated = True
                entry = satellite_service._cache[SatelliteCategory.ISS]
                with entry.lock:
                    entry.generation += 1
            return recs, warns

        tok_before = satellite_service.get_dataset_cache_token()
        with patch.object(satellite_service, "get_iss", side_effect=refresh_during_snapshot):
            _, _, _, _, snap_tok = satellite_service.capture_dataset_snapshot_with_token()
        assert snap_tok is not None and snap_tok != tok_before

    def test_independent_direct_skyfield_dense_validation(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            res = collision_service.screen_collisions(
                mode=ScreeningMode.ALL_PAIRS,
                start_time=BASE_TIME,
                horizon_hours=0.25,
                step_seconds=60,
                threshold_km=80.0,
            )
        assert res.summary.completeness == ScreeningCompleteness.COMPLETE

        records_by_cat, _, _, _ = satellite_service.capture_dataset_snapshot()
        all_recs = sorted(
            records_by_cat[SatelliteCategory.ISS]
            + records_by_cat[SatelliteCategory.STARLINK]
            + records_by_cat[SatelliteCategory.DEBRIS],
            key=lambda r: (r.norad_cat_id, r.category.value),
        )
        ts = satellite_service.get_shared_timescale()
        dense_secs = np.arange(0.0, 900.0 + 1e-9, 2.0)
        dense_times = [BASE_TIME + timedelta(seconds=float(s)) for s in dense_secs]
        t_vec = ts.from_datetimes(dense_times)

        pos_list = []
        vel_list = []
        for rec in all_recs:
            sat, err = orbit_service.get_or_build_earth_satellite(rec)
            assert sat is not None and err is None
            geo = sat.at(t_vec)
            pos_list.append(np.asarray(geo.position.km, dtype=np.float64).T)
            vel_list.append(np.asarray(geo.velocity.km_per_s, dtype=np.float64).T)

        detected_by_pair = {}
        for ev in res.events:
            key = (ev.object_a.norad_cat_id, ev.object_b.norad_cat_id)
            detected_by_pair.setdefault(key, []).append(ev)

        for i in range(len(all_recs)):
            for j in range(i + 1, len(all_recs)):
                r_rel = pos_list[j] - pos_list[i]
                d = np.linalg.norm(r_rel, axis=1)
                min_idx = int(np.argmin(d))
                if d[min_idx] <= 79.0:
                    key = (all_recs[i].norad_cat_id, all_recs[j].norad_cat_id)
                    assert key in detected_by_pair
                    best_ev = min(detected_by_pair[key], key=lambda e: e.minimum_separation_km)
                    assert best_ev.minimum_separation_km <= d[min_idx] + 1e-6
                    v_rel = vel_list[j][min_idx] - vel_list[i][min_idx]
                    assert abs(best_ev.relative_speed_km_s - float(np.linalg.norm(v_rel))) < 0.25

    def test_metadata_only_changes_invalidate_both_cache_paths_and_sync_warnings(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r1 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                threshold_km=100.0,
            )
            assert r1.summary.served_from_cache is False
            assert r1.summary.data_source_status == "live"

            entry = satellite_service._cache[SatelliteCategory.ISS]
            with entry.lock:
                entry.data_origin = satellite_service.DataSourceStatus.DEMONSTRATION
                entry.last_success_warnings = ["metadata-only-warning"]

            with patch.object(satellite_service, "get_dataset_cache_token", return_value=None):
                r2 = collision_service.screen_collisions(
                    mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                    start_time=BASE_TIME,
                    horizon_hours=1.0,
                    threshold_km=100.0,
                )
            assert r2.summary.served_from_cache is False
            assert r2.summary.data_source_status == "demonstration"
            assert "metadata-only-warning" in r2.summary.warnings

            with entry.lock:
                entry.last_success_warnings = ["updated-warning-only"]
            r3 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_SATELLITES,
                start_time=BASE_TIME,
                horizon_hours=1.0,
                threshold_km=100.0,
            )
            assert r3.summary.served_from_cache is False
            assert "updated-warning-only" in r3.summary.warnings

            orig_get_iss = satellite_service.get_iss
            def stale_then_live():
                recs, _ = orig_get_iss()
                with entry.lock:
                    entry.data_origin = satellite_service.DataSourceStatus.LIVE
                    entry.freshness = satellite_service.DataFreshness.FRESH
                    entry.last_success_warnings = ["fresh-synced-warning"]
                return recs, ["stale-pre-refresh-warning"]

            with patch.object(satellite_service, "get_iss", side_effect=stale_then_live):
                _, warns_by_cat, origins_by_cat, _, _ = satellite_service.capture_dataset_snapshot_with_token()
            assert origins_by_cat[SatelliteCategory.ISS] == satellite_service.DataSourceStatus.LIVE
            assert warns_by_cat[SatelliteCategory.ISS] == ["fresh-synced-warning"]

    def test_low_orbit_120s_step_radial_bound_and_spacecraft_priority(self):
        # 1) Circular 350 km LEO objects moving purely tangentially at 120s coarse step
        # must remain inside the orbital domain (r_dot == 0), avoiding false broad-phase floods.
        omega = 7.7 / 6721.0
        recs_leo = [
            _make_record(91000, SatelliteCategory.ISS, "LEO-ISS"),
            _make_record(91001, SatelliteCategory.STARLINK, "LEO-STAR-1"),
            _make_record(91002, SatelliteCategory.DEBRIS, "LEO-DEB-1"),
        ]
        phases = [0.0, 0.8, 1.6]
        eval_leo = _make_analytical_evaluator([
            lambda t, phi=ph: (
                np.array([6721.0 * math.cos(omega * t + phi), 6721.0 * math.sin(omega * t + phi), 0.0]),
                np.array([-7.7 * math.sin(omega * t + phi), 7.7 * math.cos(omega * t + phi), 0.0]),
                True,
            )
            for ph in phases
        ])
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [recs_leo[0]], SatelliteCategory.STARLINK: [recs_leo[1]], SatelliteCategory.DEBRIS: [recs_leo[2]]},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            res_120 = collision_service.screen_collisions(
                mode=ScreeningMode.ALL_PAIRS,
                start_time=BASE_TIME,
                horizon_hours=600.0 / 3600.0,
                step_seconds=120,
                threshold_km=25.0,
                evaluator=eval_leo,
            )
        assert res_120.summary.completeness == ScreeningCompleteness.COMPLETE
        assert res_120.summary.candidate_intervals == 0
        assert res_120.summary.total_events_detected == 0

        # 2) Under tight refinement budget, active spacecraft pairs are refined before debris-debris pairs.
        debris_recs = [_make_record(92000 + i, SatelliteCategory.DEBRIS, f"DEB-{i}") for i in range(5)]
        iss_rec = _make_record(92999, SatelliteCategory.ISS, "PRIORITY-ISS")
        fns = [
            lambda t: (np.array([7000.0 + 7.5 * (t - 25.0), 0.0, 0.0]), np.array([7.5, 0.0, 0.0]), True),
            lambda t: (np.array([7000.0 - 7.5 * (t - 25.0), 1.0, 0.0]), np.array([-7.5, 0.0, 0.0]), True),
            lambda t: (np.array([7150.0 + 7.5 * (t - 35.0), 0.0, 0.0]), np.array([7.5, 0.0, 0.0]), True),
            lambda t: (np.array([7150.0 - 7.5 * (t - 35.0), 1.0, 0.0]), np.array([-7.5, 0.0, 0.0]), True),
            lambda t: (np.array([8200.0 - 7.5 * (t - 45.0), 1.2, 0.0]), np.array([-7.5, 0.0, 0.0]), True),
            lambda t: (np.array([8200.0 + 7.5 * (t - 45.0), 0.0, 0.0]), np.array([7.5, 0.0, 0.0]), True),
        ]
        with patch.object(satellite_service, "capture_dataset_snapshot", return_value=(
            {SatelliteCategory.ISS: [iss_rec], SatelliteCategory.STARLINK: [], SatelliteCategory.DEBRIS: debris_recs},
            {c: [] for c in SatelliteCategory},
            {c: satellite_service.DataSourceStatus.DEMONSTRATION for c in SatelliteCategory},
            True,
        )):
            with patch.object(collision_service, "COLLISION_MAX_REFINEMENT_EVALS_PER_SCREENING", 120):
                res_pri = collision_service.screen_collisions(
                    mode=ScreeningMode.ALL_PAIRS,
                    start_time=BASE_TIME,
                    horizon_hours=60.0 / 3600.0,
                    step_seconds=60,
                    threshold_km=25.0,
                    evaluator=_make_analytical_evaluator(fns),
                )
        maneuverable = [
            e for e in res_pri.events
            if e.object_a.category != SatelliteCategory.DEBRIS or e.object_b.category != SatelliteCategory.DEBRIS
        ]
        assert len(maneuverable) == 1
        assert maneuverable[0].object_a.object_name == "DEB-4"
        assert maneuverable[0].object_b.object_name == "PRIORITY-ISS"
        assert res_pri.summary.unresolved_intervals >= 1
