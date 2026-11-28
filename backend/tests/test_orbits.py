"""
Automated test suite for Step 2: Orbital position calculation, SGP4 trajectory
prediction, internal batch propagation, and ``/api/orbits`` endpoints.

Tests are split into:
1. Offline unit/integration tests (mocked HTTP only; real Skyfield/SGP4 math).
2. Coordinated live integration tests (``@pytest.mark.live``) using real
   CelesTrak OMM data.
"""

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from skyfield.api import EarthSatellite, load as sf_load, wgs84

os.environ["KESSLER_SKIP_PRELOAD"] = "1"

from fastapi.testclient import TestClient
from app.main import app
from app.models.satellite import SatelliteCategory, SatelliteRecord
from app.services import orbit_service, satellite_service
from app.services.orbit_service import InvalidParametersError, PropagationFailedError
from tests.test_satellites import DEBRIS_CSV, OMM_CSV_HEADER, SAMPLE_CSV, STARLINK_CSV

client = TestClient(app, raise_server_exceptions=False)

# Fixed historical UTC timestamp close to the 2024-06-15 fixture epochs
FIXED_CALC_TIME = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)


def _mock_fetch_all(url: str) -> str:
    if "CATNR=25544" in url:
        return SAMPLE_CSV
    if "GROUP=starlink" in url:
        return STARLINK_CSV
    if "GROUP=cosmos-2251-debris" in url or "NAME=COSMOS" in url:
        return DEBRIS_CSV
    return ""


@pytest.fixture(autouse=True)
def _clean_caches(tmp_path):
    with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(tmp_path / "unit_orbits_cache.db")):
        satellite_service.reset_cache()
        orbit_service.clear_satellite_cache()
        yield
        satellite_service.reset_cache()
        orbit_service.clear_satellite_cache()


# ---------------------------------------------------------------------------
# B. Numerical correctness (real Skyfield calculations, no Skyfield mocks)
# ---------------------------------------------------------------------------

class TestNumericalCorrectness:
    @pytest.mark.parametrize(
        "norad_id,csv_text",
        [
            (25544, SAMPLE_CSV),
            (44713, STARLINK_CSV),
            (34454, DEBRIS_CSV),
        ],
    )
    def test_position_matches_direct_skyfield(self, norad_id, csv_text):
        """Service position, velocity, speed, and WGS84 match direct Skyfield."""
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            resp = orbit_service.calculate_single_position(norad_id=norad_id, at=FIXED_CALC_TIME)

        # Direct Skyfield reference calculation from the exact same OMM record
        rec = satellite_service.get_satellite_by_norad_id(norad_id)
        assert rec is not None
        ts = sf_load.timescale(builtin=True)
        sat = EarthSatellite.from_omm(ts, rec.raw_omm)
        geocentric = sat.at(ts.from_datetime(FIXED_CALC_TIME))
        ref_pos = geocentric.position.km
        ref_vel = geocentric.velocity.km_per_s
        ref_speed = float(np.linalg.norm(ref_vel))
        ref_geo = wgs84.subpoint(geocentric)

        assert resp.coordinate_frame == "GCRS"
        assert resp.geographic_datum == "WGS84"
        assert resp.calculation_timestamp_utc == FIXED_CALC_TIME

        assert math.isclose(resp.position.x_km, float(ref_pos[0]), rel_tol=1e-12, abs_tol=1e-9)
        assert math.isclose(resp.position.y_km, float(ref_pos[1]), rel_tol=1e-12, abs_tol=1e-9)
        assert math.isclose(resp.position.z_km, float(ref_pos[2]), rel_tol=1e-12, abs_tol=1e-9)

        assert math.isclose(resp.velocity.vx_km_s, float(ref_vel[0]), rel_tol=1e-12, abs_tol=1e-9)
        assert math.isclose(resp.velocity.vy_km_s, float(ref_vel[1]), rel_tol=1e-12, abs_tol=1e-9)
        assert math.isclose(resp.velocity.vz_km_s, float(ref_vel[2]), rel_tol=1e-12, abs_tol=1e-9)
        assert math.isclose(resp.velocity.speed_km_s, ref_speed, rel_tol=1e-12, abs_tol=1e-9)

        assert math.isclose(resp.geographic.latitude_deg, float(ref_geo.latitude.degrees), abs_tol=1e-9)
        assert math.isclose(resp.geographic.longitude_deg, float(ref_geo.longitude.degrees), abs_tol=1e-9)
        assert math.isclose(resp.geographic.altitude_km, float(ref_geo.elevation.km), abs_tol=1e-9)


# ---------------------------------------------------------------------------
# C. Trajectory generation
# ---------------------------------------------------------------------------

class TestTrajectoryGeneration:
    def test_default_24h_60s_trajectory_has_1441_samples(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            pred = orbit_service.predict_trajectory(
                norad_id=25544,
                start_time=FIXED_CALC_TIME,
                duration_hours=24,
                step_seconds=60,
            )

        assert pred.requested_samples == 1441
        assert pred.successful_samples == 1441
        assert pred.failed_samples == 0
        assert pred.trajectory[0].timestamp_utc == FIXED_CALC_TIME
        assert pred.trajectory[-1].timestamp_utc == FIXED_CALC_TIME + timedelta(hours=24)

        # Chronological order with no duplicates and changing positions
        times = [s.timestamp_utc for s in pred.trajectory]
        assert times == sorted(times)
        assert len(set(times)) == len(times)
        assert pred.trajectory[0].position != pred.trajectory[1].position

    def test_non_divisible_duration_includes_final_endpoint(self):
        # 0.05 hours = 180s; step = 120s -> [0s, 120s, 180s] = 3 samples
        timestamps = orbit_service.generate_trajectory_timestamps(
            start_time=FIXED_CALC_TIME,
            duration_hours=0.05,
            step_seconds=120,
        )
        assert len(timestamps) == 3
        assert timestamps[0] == FIXED_CALC_TIME
        assert timestamps[1] == FIXED_CALC_TIME + timedelta(seconds=120)
        assert timestamps[2] == FIXED_CALC_TIME + timedelta(seconds=180)

    def test_invalid_trajectory_parameters(self):
        with pytest.raises(InvalidParametersError):
            orbit_service.generate_trajectory_timestamps(FIXED_CALC_TIME, duration_hours=0, step_seconds=60)
        with pytest.raises(InvalidParametersError):
            orbit_service.generate_trajectory_timestamps(FIXED_CALC_TIME, duration_hours=100, step_seconds=60)
        with pytest.raises(InvalidParametersError):
            orbit_service.generate_trajectory_timestamps(FIXED_CALC_TIME, duration_hours=1, step_seconds=5)
        with pytest.raises(InvalidParametersError):
            # 72h at 10s = 25,921 samples > 10,000 max
            orbit_service.generate_trajectory_timestamps(FIXED_CALC_TIME, duration_hours=72, step_seconds=10)
        with pytest.raises(InvalidParametersError):
            # Naive datetime rejected
            orbit_service.generate_trajectory_timestamps(datetime(2024, 6, 15, 12, 0, 0), duration_hours=1, step_seconds=60)


# ---------------------------------------------------------------------------
# D. Batch propagation
# ---------------------------------------------------------------------------

class TestBatchPropagation:
    def test_batch_dimensions_mapping_and_mask(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            recs, _, _ = satellite_service.get_all_satellites()

        times = [FIXED_CALC_TIME, FIXED_CALC_TIME + timedelta(minutes=10), FIXED_CALC_TIME + timedelta(minutes=20)]
        batch = orbit_service.propagate_batch(recs, times)

        assert batch.positions_km.shape == (3, 3, 3)
        assert batch.velocities_km_s.shape == (3, 3, 3)
        assert batch.validity_mask.shape == (3, 3)
        assert batch.validity_mask.all()
        assert batch.norad_ids == [r.norad_cat_id for r in recs]
        assert batch.categories == [r.category for r in recs]
        assert batch.coordinate_frame == "GCRS"
        assert np.isfinite(batch.positions_km).all()
        assert np.isfinite(batch.velocities_km_s).all()

    def test_batch_partial_failure_uses_nan_and_mask(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            recs, _, _ = satellite_service.get_all_satellites()

        # Append an invalid/broken record alongside real ones
        bad_rec = SatelliteRecord(
            object_name="BROKEN_SAT",
            norad_cat_id=999999,
            category=SatelliteCategory.DEBRIS,
            retrieved_at=FIXED_CALC_TIME,
            source_category="test",
            raw_omm={},
        )
        # Also include a far-future timestamp that triggers SGP4 eccentricity error
        times = [FIXED_CALC_TIME, datetime(2100, 1, 1, tzinfo=timezone.utc)]
        batch = orbit_service.propagate_batch(recs + [bad_rec], times)

        assert batch.positions_km.shape == (4, 2, 3)
        assert batch.validity_mask[0, 0] == True
        assert batch.validity_mask[0, 1] == False
        assert np.isnan(batch.positions_km[0, 1]).all()
        assert not batch.validity_mask[3, :].any()
        assert np.isnan(batch.positions_km[3]).all()
        assert len(batch.warnings) >= 2

    def test_batch_empty_and_budget_limit(self):
        batch = orbit_service.propagate_batch([], [FIXED_CALC_TIME])
        assert batch.positions_km.shape == (0, 1, 3)
        assert batch.validity_mask.shape == (0, 1)

        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            recs, _, _ = satellite_service.get_all_satellites()
        many_times = [FIXED_CALC_TIME + timedelta(seconds=i) for i in range(1000)]
        with patch("app.services.orbit_service.ORBIT_BATCH_MAX_OBJECT_TIME_SAMPLES", 50):
            with pytest.raises(InvalidParametersError):
                orbit_service.propagate_batch(recs, many_times)


# ---------------------------------------------------------------------------
# E. Reliability, caching, and stale warnings
# ---------------------------------------------------------------------------

class TestReliabilityAndCaching:
    def test_cache_reused_across_orbit_calls_and_invalidated_on_omm_change(self):
        calls = 0

        def counting_fetch(url: str) -> str:
            nonlocal calls
            calls += 1
            return _mock_fetch_all(url)

        with patch("app.services.satellite_service._fetch_csv", side_effect=counting_fetch):
            orbit_service.calculate_single_position(25544, at=FIXED_CALC_TIME)
            orbit_service.calculate_single_position(25544, at=FIXED_CALC_TIME + timedelta(minutes=5))
            orbit_service.predict_trajectory(25544, start_time=FIXED_CALC_TIME, duration_hours=1, step_seconds=60)

        # Targeted ISS lookup downloads only ISS once across all 3 calls
        assert calls == 1

        rec = satellite_service.get_satellite_by_norad_id(25544)
        sat1, _ = orbit_service.get_or_build_earth_satellite(rec)
        sat2, _ = orbit_service.get_or_build_earth_satellite(rec)
        assert sat1 is sat2

        # Change epoch -> derived EarthSatellite must be invalidated and rebuilt
        updated_omm = dict(rec.raw_omm)
        updated_omm["EPOCH"] = "2024-06-16T10:30:00.000000"
        updated_rec = rec.model_copy(update={"epoch": "2024-06-16T10:30:00.000000", "raw_omm": updated_omm})
        sat3, _ = orbit_service.get_or_build_earth_satellite(updated_rec)
        assert sat3 is not sat1

    def test_stale_orbital_element_warning_and_timestamps_distinct(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            far_future = FIXED_CALC_TIME + timedelta(days=10)
            resp = orbit_service.calculate_single_position(25544, at=far_future)

        assert resp.orbital_epoch != str(resp.retrieved_at)
        assert resp.calculation_timestamp_utc == far_future
        assert resp.orbital_element_age_seconds > 7 * 86400
        assert any("warning threshold" in w.lower() for w in resp.warnings)

    def test_failure_cooldown_prevents_immediate_repeated_retries(self):
        calls = 0

        def failing_fetch(url: str) -> str:
            nonlocal calls
            calls += 1
            raise httpx.TimeoutException("timeout")

        with patch("app.services.satellite_service._fetch_csv", side_effect=failing_fetch):
            satellite_service.get_iss()
            first_calls = calls
            _, warns = satellite_service.get_iss()
            assert calls == first_calls
            assert any("cooldown" in w.lower() for w in warns)

    def test_known_object_with_propagation_failure_raises_422_not_404(self):
        bad_omm_csv = (
            OMM_CSV_HEADER
            + "BROKEN_ISS,1998-067A,2024-06-15T10:30:00.000000,"
            "15.4956,0.0006,51.64,290.1,123.4,200.9,0,U,25544,999,45678,0.00003,0.0001,0\n"
        )
        with patch("app.services.satellite_service._fetch_csv", return_value=bad_omm_csv):
            # Force a known object to fail SGP4 at an extreme date
            resp = client.get("/api/orbits/25544/position?at=2100-01-01T00:00:00Z")
        assert resp.status_code == 422
        assert resp.json()["detail"]["error"] == "propagation_failed"


# ---------------------------------------------------------------------------
# F. API endpoint tests
# ---------------------------------------------------------------------------

class TestOrbitEndpoints:
    def test_positions_endpoint_and_filtering(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            resp = client.get("/api/orbits/positions?category=iss&at=2024-06-15T12:00:00Z")
        assert resp.status_code == 200
        data = resp.json()
        assert data["coordinate_frame"] == "GCRS"
        assert data["geographic_datum"] == "WGS84"
        assert data["successful_count"] == 1
        assert data["failed_count"] == 0
        assert data["positions"][0]["norad_cat_id"] == 25544
        # Ensure strict JSON compliance (no NaN/Infinity)
        json.dumps(data, allow_nan=False)

    def test_single_position_and_trajectory_endpoints(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            pos_resp = client.get("/api/orbits/25544/position?at=2024-06-15T12:00:00Z")
            traj_resp = client.get(
                "/api/orbits/25544/trajectory?start_time=2024-06-15T12:00:00Z&duration_hours=1&step_seconds=60"
            )

        assert pos_resp.status_code == 200
        assert pos_resp.json()["norad_cat_id"] == 25544

        assert traj_resp.status_code == 200
        tdata = traj_resp.json()
        assert tdata["requested_samples"] == 61
        assert tdata["successful_samples"] == 61
        assert tdata["failed_samples"] == 0
        json.dumps(tdata, allow_nan=False)

    def test_unknown_norad_returns_404_and_naive_timestamp_returns_422(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r404 = client.get("/api/orbits/9999999/position")
            r422 = client.get("/api/orbits/25544/position?at=2024-06-15T12:00:00")
        assert r404.status_code == 404
        assert r422.status_code == 422

    def test_provider_unavailable_returns_503(self):
        mock_resp = httpx.Response(503, request=httpx.Request("GET", "https://celestrak.org"))
        with patch(
            "app.services.satellite_service._fetch_csv",
            side_effect=httpx.HTTPStatusError("503", request=mock_resp.request, response=mock_resp),
        ):
            r503 = client.get("/api/orbits/positions")
        assert r503.status_code == 503


class TestHardenedStep2:
    def test_targeted_iss_lookup_does_not_fetch_unrelated_categories(self):
        called_urls = []

        def track_fetch(url: str) -> str:
            called_urls.append(url)
            return _mock_fetch_all(url)

        with patch("app.services.satellite_service._fetch_csv", side_effect=track_fetch):
            resp = client.get("/api/orbits/25544/position?at=2024-06-15T12:00:00Z")

        assert resp.status_code == 200
        assert len(called_urls) == 1
        assert "CATNR=25544" in called_urls[0]

    def test_uncertain_lookup_returns_503_when_incomplete_vs_404_when_complete(self):
        def partial_fail(url: str) -> str:
            if "CATNR=25544" in url:
                return SAMPLE_CSV
            resp = httpx.Response(503, request=httpx.Request("GET", url))
            raise httpx.HTTPStatusError("503", request=resp.request, response=resp)

        with patch("app.services.satellite_service._fetch_csv", side_effect=partial_fail):
            r503 = client.get("/api/orbits/9999999/position")
        assert r503.status_code == 503

        satellite_service.reset_cache()
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            r404 = client.get("/api/orbits/9999999/position")
        assert r404.status_code == 404

    def test_explicit_utc_orbital_epoch_preserves_raw_omm(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            resp = orbit_service.calculate_single_position(25544, at=FIXED_CALC_TIME)
            rec = satellite_service.get_satellite_by_norad_id(25544)

        assert resp.orbital_epoch == "2024-06-15T10:30:00Z"
        assert rec.raw_omm["EPOCH"] == "2024-06-15T10:30:00.000000"

    def test_trajectory_timestamps_edge_cases(self):
        with pytest.raises(InvalidParametersError):
            orbit_service.generate_trajectory_timestamps(FIXED_CALC_TIME, duration_hours=float("nan"), step_seconds=60)
        with pytest.raises(InvalidParametersError):
            orbit_service.generate_trajectory_timestamps(FIXED_CALC_TIME, duration_hours=float("inf"), step_seconds=60)
        with pytest.raises(InvalidParametersError):
            orbit_service.generate_trajectory_timestamps(FIXED_CALC_TIME, duration_hours=1e-12, step_seconds=60)
        with pytest.raises(InvalidParametersError):
            orbit_service.generate_trajectory_timestamps(datetime(9999, 12, 31, 23, 0, 0, tzinfo=timezone.utc), duration_hours=2, step_seconds=60)

    def test_vectorized_and_batch_agree_with_scalar(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            recs, _, _ = satellite_service.get_all_satellites()
            traj = orbit_service.predict_trajectory(25544, start_time=FIXED_CALC_TIME, duration_hours=0.1, step_seconds=180)
            scalar_end = orbit_service.calculate_single_position(25544, at=traj.trajectory[-1].timestamp_utc)
            batch = orbit_service.propagate_batch(recs, [s.timestamp_utc for s in traj.trajectory])

        assert math.isclose(traj.trajectory[-1].position.x_km, scalar_end.position.x_km, abs_tol=1e-9)
        assert math.isclose(traj.trajectory[-1].geographic.altitude_km, scalar_end.geographic.altitude_km, abs_tol=1e-9)
        iss_idx = batch.norad_ids.index(25544)
        assert math.isclose(float(batch.positions_km[iss_idx, -1, 0]), scalar_end.position.x_km, abs_tol=1e-9)
        assert math.isclose(float(batch.velocities_km_s[iss_idx, -1, 2]), scalar_end.velocity.vz_km_s, abs_tol=1e-9)
        assert batch.orbital_epochs_utc[iss_idx] == "2024-06-15T10:30:00Z"
        assert batch.max_abs_orbital_element_age_seconds[iss_idx] is not None

    def test_trajectory_endpoint_age_warning_and_complete_failure(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            near_threshold = FIXED_CALC_TIME + timedelta(days=6, hours=20)
            pred = orbit_service.predict_trajectory(25544, start_time=near_threshold, duration_hours=24, step_seconds=3600)
            assert any("warning threshold" in w.lower() for w in pred.warnings)

            with pytest.raises(PropagationFailedError):
                orbit_service.predict_trajectory(
                    25544,
                    start_time=datetime(2100, 1, 1, tzinfo=timezone.utc),
                    duration_hours=1,
                    step_seconds=60,
                )

    def test_unexpected_shapes_mismatched_messages_and_geo_failure(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            recs, _, _ = satellite_service.get_all_satellites()

        fake_sat_bad_shape = SimpleNamespace(
            at=lambda t: SimpleNamespace(
                position=SimpleNamespace(km=np.zeros((3, 1))),
                velocity=SimpleNamespace(km_per_s=np.zeros((3, 1))),
                message=[None, None],
            )
        )
        with patch("app.services.orbit_service.get_or_build_earth_satellite", return_value=(fake_sat_bad_shape, None)):
            with pytest.raises(PropagationFailedError):
                orbit_service.predict_trajectory(25544, start_time=FIXED_CALC_TIME, duration_hours=0.05, step_seconds=60)

        fake_sat_bad_msg = SimpleNamespace(
            at=lambda t: SimpleNamespace(
                position=SimpleNamespace(km=np.zeros((3, 4))),
                velocity=SimpleNamespace(km_per_s=np.zeros((3, 4))),
                message=[None],
            )
        )
        with patch("app.services.orbit_service.get_or_build_earth_satellite", return_value=(fake_sat_bad_msg, None)):
            with pytest.raises(PropagationFailedError):
                orbit_service.predict_trajectory(25544, start_time=FIXED_CALC_TIME, duration_hours=0.05, step_seconds=60)

        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            with patch("app.services.orbit_service.wgs84.subpoint", side_effect=RuntimeError("wgs84 failure")):
                r_geo = client.get("/api/orbits/25544/position?at=2024-06-15T12:00:00Z")
        assert r_geo.status_code == 422
        assert r_geo.json()["detail"]["error"] == "propagation_failed"

    def test_batch_duplicate_norad_rejected_and_metadata_aligned(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            recs, _, _ = satellite_service.get_all_satellites()

        with pytest.raises(InvalidParametersError):
            orbit_service.propagate_batch([recs[0], recs[0]], [FIXED_CALC_TIME])

        bad_rec = SatelliteRecord(
            object_name="NO_EPOCH_SAT",
            norad_cat_id=888888,
            category=SatelliteCategory.DEBRIS,
            epoch=None,
            retrieved_at=FIXED_CALC_TIME,
            source_category="test",
            raw_omm={},
        )
        batch = orbit_service.propagate_batch(recs + [bad_rec], [FIXED_CALC_TIME, FIXED_CALC_TIME + timedelta(minutes=10)])
        assert len(batch.orbital_epochs_utc) == 4
        assert len(batch.max_abs_orbital_element_age_seconds) == 4
        assert len(batch.reliability_warnings) == 4
        assert batch.orbital_epochs_utc[3] is None
        assert any("missing or unparseable" in w.lower() for w in batch.reliability_warnings[3])
        assert batch.total_failed_objects == 1

    def test_derived_satellite_cache_concurrency_and_bounded_lifecycle(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            rec = satellite_service.get_all_satellites()[0][0]

        with ThreadPoolExecutor(max_workers=8) as pool:
            built = list(pool.map(lambda _: orbit_service.get_or_build_earth_satellite(rec)[0], range(16)))
        assert all(s is built[0] for s in built)

        with patch("app.services.orbit_service.MAX_DERIVED_SATELLITE_CACHE_SIZE", 3):
            orbit_service.clear_satellite_cache()
            for idx in range(5):
                cloned = rec.model_copy(update={"norad_cat_id": 100000 + idx})
                orbit_service.get_or_build_earth_satellite(cloned)
            assert len(orbit_service._satellite_cache) == 3

    def test_config_validation_rejects_invalid_values(self):
        from app import config as cfg
        with patch.dict(os.environ, {"CACHE_DURATION_SECONDS": "60"}):
            with pytest.raises(ValueError):
                cfg._parse_int_env("CACHE_DURATION_SECONDS", "7200", minimum=7200)
        with patch.dict(os.environ, {"ORBIT_EPOCH_AGE_WARNING_DAYS": "nan"}):
            with pytest.raises(ValueError):
                cfg._parse_float_env("ORBIT_EPOCH_AGE_WARNING_DAYS", "7", minimum=0.0, exclusive_min=True)

    def test_bounded_593_object_24h_workload(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            base_recs, _, _ = satellite_service.get_all_satellites()

        synthetic_recs = [
            base_recs[i % len(base_recs)].model_copy(update={"norad_cat_id": 500000 + i})
            for i in range(593)
        ]
        full_grid = orbit_service.generate_trajectory_timestamps(
            start_time=FIXED_CALC_TIME, duration_hours=24, step_seconds=60
        )
        assert len(full_grid) == 1441

        max_time_window = 500000 // len(synthetic_recs)
        total_valid = 0
        windows = 0
        for start in range(0, len(full_grid), max_time_window):
            window_times = full_grid[start : start + max_time_window]
            res = orbit_service.propagate_batch(synthetic_recs, window_times)
            windows += 1
            total_valid += int(res.validity_mask.sum())

        assert windows >= 2
        assert total_valid == 593 * 1441

    def test_restored_sqlite_records_produce_identical_propagation_and_demo_ref_time(self, tmp_path):
        db_file = tmp_path / "orbits_persist.db"
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_file)):
            with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
                live_pos = orbit_service.calculate_single_position(25544, at=FIXED_CALC_TIME)

            satellite_service.reset_cache(clear_persistent=False)
            orbit_service.clear_satellite_cache()
            satellite_service.load_persisted_cache()

            with patch.object(satellite_service, "KESSLER_OFFLINE_MODE", True):
                with patch.object(orbit_service, "KESSLER_DEMO_REFERENCE_TIME", FIXED_CALC_TIME):
                    with patch("app.services.satellite_service._fetch_csv", side_effect=AssertionError("Network disabled")):
                        resp = client.get("/api/orbits/25544/position")
                        traj = client.get("/api/orbits/25544/trajectory?duration_hours=1&step_seconds=60")

            assert resp.status_code == 200
            rdata = resp.json()
            assert rdata["offline_mode"] is True
            assert rdata["reference_time_mode"] == "fixed_demo"
            assert rdata["data_source_status"] == "persisted"
            assert math.isclose(rdata["position"]["x_km"], live_pos.position.x_km, abs_tol=1e-12)
            assert math.isclose(rdata["velocity"]["speed_km_s"], live_pos.velocity.speed_km_s, abs_tol=1e-12)
            assert math.isclose(rdata["geographic"]["altitude_km"], live_pos.geographic.altitude_km, abs_tol=1e-12)
            json.dumps(rdata, allow_nan=False)

            assert traj.status_code == 200
            tdata = traj.json()
            assert tdata["requested_samples"] == 61
            assert tdata["successful_samples"] == 61
            assert tdata["reference_time_mode"] == "fixed_demo"
            json.dumps(tdata, allow_nan=False)


@pytest.mark.live
class TestLiveOrbits:
    """Run with: python -m pytest tests/test_orbits.py -v -m live -s"""

    def test_live_coordinated_propagation_suite(self):
        satellite_service.reset_cache()
        orbit_service.clear_satellite_cache()

        now_utc = datetime.now(timezone.utc)
        category_results = {}
        usable_records = []

        for cat_name, getter in (
            ("iss", satellite_service.get_iss),
            ("starlink", satellite_service.get_starlink),
            ("debris", satellite_service.get_debris),
        ):
            recs, warns = getter()
            category_results[cat_name] = (recs, warns)
            usable_records.extend(recs)
            print(f"\n[LIVE {cat_name.upper()}] records={len(recs)}, warnings={warns}")

        iss_recs, iss_warns = category_results["iss"]
        if iss_recs:
            iss_pos = orbit_service.calculate_single_position(25544, at=now_utc)
            iss_traj = orbit_service.predict_trajectory(25544, start_time=now_utc, duration_hours=24, step_seconds=60)
            print(
                f"[LIVE ISS POS] ({iss_pos.position.x_km:.2f}, {iss_pos.position.y_km:.2f}, {iss_pos.position.z_km:.2f}) km, "
                f"speed={iss_pos.velocity.speed_km_s:.3f} km/s, "
                f"geo=({iss_pos.geographic.latitude_deg:.2f}, {iss_pos.geographic.longitude_deg:.2f}, {iss_pos.geographic.altitude_km:.2f} km)"
            )
            print(
                f"[LIVE ISS TRAJ] requested={iss_traj.requested_samples}, "
                f"successful={iss_traj.successful_samples}, failed={iss_traj.failed_samples}"
            )
            assert iss_traj.requested_samples == 1441
            assert iss_traj.successful_samples == iss_traj.requested_samples

        starlink_recs, starlink_warns = category_results["starlink"]
        if starlink_recs:
            starlink_res = orbit_service.calculate_positions(category="starlink", limit=100, at=now_utc)
            print(
                f"[LIVE STARLINK POS] total={starlink_res.total_available}, "
                f"ok={starlink_res.successful_count}, failed={starlink_res.failed_count}"
            )
            assert starlink_res.successful_count > 0

        debris_recs, debris_warns = category_results["debris"]
        if debris_recs:
            debris_res = orbit_service.calculate_positions(category="debris", limit=1000, at=now_utc)
            print(
                f"[LIVE DEBRIS POS] total={debris_res.total_available}, "
                f"ok={debris_res.successful_count}, failed={debris_res.failed_count}, "
                f"warnings={debris_res.warnings[:3]}"
            )
            assert debris_res.successful_count > 0

        if usable_records:
            subset = (
                [r for r in usable_records if r.category == SatelliteCategory.ISS][:1]
                + [r for r in usable_records if r.category == SatelliteCategory.STARLINK][:5]
                + [r for r in usable_records if r.category == SatelliteCategory.DEBRIS][:10]
            )
            grid = orbit_service.generate_trajectory_timestamps(start_time=now_utc, duration_hours=2, step_seconds=60)
            t0 = time.perf_counter()
            batch = orbit_service.propagate_batch(subset, grid)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"[LIVE BATCH] shape={batch.positions_km.shape}, valid={int(batch.validity_mask.sum())}/{batch.validity_mask.size}, "
                f"elapsed={elapsed_ms:.2f} ms"
            )
            assert batch.positions_km.shape == (len(subset), len(grid), 3)
            assert batch.validity_mask.any()
            assert np.isfinite(batch.positions_km[batch.validity_mask]).all()

        unavailable = [name for name, (recs, _) in category_results.items() if not recs]
        if unavailable:
            pytest.fail(
                f"Live categories unavailable from CelesTrak: {unavailable}; "
                f"details={{k: category_results[k][1] for k in unavailable}}"
            )
