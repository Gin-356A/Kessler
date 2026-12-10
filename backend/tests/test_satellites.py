"""
Automated test suite for the Kessler satellite API.

Tests are split into two groups:

1. **Unit tests** (mocked) — run offline against synthetic OMM CSV responses.
   These exercise parsing, validation, caching, error handling, Skyfield
   ``EarthSatellite.from_omm()`` compatibility, and the FastAPI endpoints
   without depending on CelesTrak being online.

2. **Live integration test** — marked with ``@pytest.mark.live`` and skipped
   by default.  Run with ``pytest -m live`` to hit the real CelesTrak API
   and verify that actual satellite data can be downloaded and parsed.

Run the full (mocked) suite:
    pytest tests/ -v -m "not live"

Run only live integration tests:
    pytest tests/ -v -m live
"""

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from unittest.mock import patch, MagicMock

import httpx
import pytest
from skyfield.api import EarthSatellite, load as sf_load

# Skip the automatic data preload during unit tests
os.environ["KESSLER_SKIP_PRELOAD"] = "1"

from fastapi.testclient import TestClient
from app.main import app
from app.models.satellite import (
    DataFreshness,
    SatelliteCategory,
)
from app.services import satellite_service


# ---------------------------------------------------------------------------
# Sample OMM CSV data (official 17-column CelesTrak GP CSV format, no TLEs)
# ---------------------------------------------------------------------------

OMM_CSV_HEADER = (
    "OBJECT_NAME,OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,"
    "RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,EPHEMERIS_TYPE,"
    "CLASSIFICATION_TYPE,NORAD_CAT_ID,ELEMENT_SET_NO,REV_AT_EPOCH,"
    "BSTAR,MEAN_MOTION_DOT,MEAN_MOTION_DDOT\n"
)

SAMPLE_CSV = (
    OMM_CSV_HEADER
    + "ISS (ZARYA),1998-067A,2024-06-15T10:30:00.000000,"
    "15.49560532,0.0006703,51.6412,290.1234,123.4567,200.9876,"
    "0,U,25544,999,45678,0.000038808,0.00016868,0\n"
)

STARLINK_CSV = (
    OMM_CSV_HEADER
    + "STARLINK-1007,2019-074A,2024-06-15T08:00:00.000000,"
    "15.06300000,0.0001500,53.0500,100.0000,80.0000,280.0000,"
    "0,U,44713,999,12345,0.00022000,0.00000000,0\n"
)

DEBRIS_CSV = (
    OMM_CSV_HEADER
    + "COSMOS 2251 DEB,1993-036BBA,2024-06-15T06:00:00.000000,"
    "14.60000000,0.0100000,74.0000,200.0000,150.0000,210.0000,"
    "0,U,34454,999,98765,0.00010000,0.00000000,0\n"
)

# 6-digit NORAD catalog ID sample (supports >99999 catalog numbers)
MODERN_ID_CSV = (
    OMM_CSV_HEADER
    + "OBJECT A,2025-001A,2025-01-15T06:00:00.000000,"
    "15.20000000,0.0005000,97.4000,120.0000,90.0000,180.0000,"
    "0,U,270001,999,100,0.00010000,0.00001000,0\n"
)


# ---------------------------------------------------------------------------
# Helper: mock _fetch_csv to return category-appropriate CSV
# ---------------------------------------------------------------------------

def _mock_fetch_all(url: str) -> str:
    """Return appropriate mock CSV data based on the URL."""
    if "CATNR=25544" in url:
        return SAMPLE_CSV
    elif "GROUP=starlink" in url:
        return STARLINK_CSV
    elif "GROUP=cosmos-2251-debris" in url or "NAME=COSMOS" in url:
        return DEBRIS_CSV
    return ""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_cache(tmp_path, monkeypatch):
    """Clear the in-memory cache and isolate unit tests from deployment catalog defaults."""
    from app import config as _cfg

    monkeypatch.setattr(_cfg, "CELESTRAK_DEBRIS_GROUPS", ("cosmos-2251-debris",))
    monkeypatch.setattr(_cfg, "CATALOG_SELECTION_STRATEGY", "legacy")
    monkeypatch.setattr(_cfg, "CATALOG_MAX_OBJECTS", 0)
    monkeypatch.setattr(_cfg, "STARLINK_SAMPLE_SIZE", 10)
    monkeypatch.setattr(satellite_service, "STARLINK_SAMPLE_SIZE", 10)
    monkeypatch.setattr(_cfg, "CELESTRAK_MAX_RETRIES", 0)
    with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(tmp_path / "unit_cache.db")):
        satellite_service.reset_cache()
        yield
        satellite_service.reset_cache()


# TestClient with lifespan preload disabled via env var
client = TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# 1. Health endpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_ok(self):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["application"] == "Kessler"
        assert data["status"] == "operational"
        assert "version" in data


# ---------------------------------------------------------------------------
# 2–3. Satellite list & detail endpoints
# ---------------------------------------------------------------------------

class TestSatelliteListEndpoint:
    def test_list_all_satellites(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            response = client.get("/api/satellites")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["satellites"]) == 3
        assert data["cache_status"] == "fresh"
        assert data["last_retrieved_at"] is not None

    def test_satellite_detail_found(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            client.get("/api/satellites")
            response = client.get("/api/satellites/25544")
        assert response.status_code == 200
        data = response.json()
        assert data["norad_cat_id"] == 25544
        assert data["object_name"] == "ISS (ZARYA)"
        assert data["skyfield_valid"] is True


# ---------------------------------------------------------------------------
# 4. Invalid NORAD ID
# ---------------------------------------------------------------------------

class TestInvalidNoradId:
    def test_404_for_unknown_id(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            response = client.get("/api/satellites/9999999")
        assert response.status_code == 404
        assert "9999999" in response.json()["detail"]


# ---------------------------------------------------------------------------
# 5. Category filtering & debris fallback
# ---------------------------------------------------------------------------

class TestCategoryFiltering:
    def test_filter_by_iss(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            response = client.get("/api/satellites?category=iss")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        for sat in data["satellites"]:
            assert sat["category"] == "iss"

    def test_filter_by_starlink(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            response = client.get("/api/satellites?category=starlink")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        for sat in data["satellites"]:
            assert sat["category"] == "starlink"

    def test_filter_by_debris(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            response = client.get("/api/satellites?category=debris")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        for sat in data["satellites"]:
            assert sat["category"] == "debris"

    def test_debris_falls_back_to_name_query(self):
        """If GROUP=cosmos-2251-debris is empty, fall back to NAME=COSMOS 2251 DEB."""
        called_urls = []

        def fallback_fetch(url: str) -> str:
            called_urls.append(url)
            if "GROUP=cosmos-2251-debris" in url:
                return ""
            if "NAME=COSMOS%202251%20DEB" in url:
                return DEBRIS_CSV
            return ""

        with patch("app.services.satellite_service._fetch_csv", side_effect=fallback_fetch):
            records, warnings = satellite_service.fetch_debris()

        assert len(records) == 1
        assert records[0].source_category == "NAME_COSMOS_2251_DEB"
        assert len(called_urls) == 2

    def test_invalid_category(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            response = client.get("/api/satellites?category=invalid")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0
        assert any("Unknown category" in w for w in data["warnings"])

    def test_limit_parameter(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            response = client.get("/api/satellites?limit=1")
        assert response.status_code == 200
        data = response.json()
        assert len(data["satellites"]) <= 1


# ---------------------------------------------------------------------------
# 6. Missing or invalid CSV fields & 6+ digit NORAD IDs
# ---------------------------------------------------------------------------

class TestCSVParsing:
    def test_missing_required_field(self):
        bad_csv = (
            "OBJECT_NAME,NORAD_CAT_ID,EPOCH\n"
            "TEST_SAT,,2024-01-01T00:00:00\n"
        )
        records, warnings = satellite_service._parse_csv(
            bad_csv, SatelliteCategory.ISS, "test"
        )
        assert len(records) == 0
        assert any("skipped" in w.lower() for w in warnings)

    def test_missing_headers(self):
        bad_csv = "COL_A,COL_B\nval1,val2\n"
        records, warnings = satellite_service._parse_csv(
            bad_csv, SatelliteCategory.ISS, "test"
        )
        assert len(records) == 0
        assert any("missing required headers" in w.lower() for w in warnings)

    def test_invalid_numeric_fields_reports_skyfield_warning(self):
        csv_text = (
            "OBJECT_NAME,NORAD_CAT_ID,INCLINATION,ECCENTRICITY\n"
            "TEST_SAT,99999,NOT_A_NUMBER,ALSO_BAD\n"
        )
        records, warnings = satellite_service._parse_csv(
            csv_text, SatelliteCategory.ISS, "test"
        )
        assert len(records) == 1
        assert records[0].inclination is None
        assert records[0].eccentricity is None
        assert records[0].skyfield_valid is False
        assert any("skyfield omm validation" in w.lower() for w in warnings)

    def test_supports_six_digit_norad_id(self):
        records, warnings = satellite_service._parse_csv(
            MODERN_ID_CSV, SatelliteCategory.STARLINK, "test_modern_id"
        )
        assert len(records) == 1
        assert records[0].norad_cat_id == 270001
        assert records[0].skyfield_valid is True
        assert warnings == []


# ---------------------------------------------------------------------------
# 7. Empty provider response
# ---------------------------------------------------------------------------

class TestEmptyResponse:
    def test_empty_csv(self):
        records, warnings = satellite_service._parse_csv(
            "", SatelliteCategory.ISS, "test"
        )
        assert len(records) == 0
        assert any("empty" in w.lower() for w in warnings)

    def test_whitespace_only_csv(self):
        records, warnings = satellite_service._parse_csv(
            "   \n  \n  ", SatelliteCategory.ISS, "test"
        )
        assert len(records) == 0


# ---------------------------------------------------------------------------
# 8. Network timeout and provider failure handling
# ---------------------------------------------------------------------------

class TestNetworkErrors:
    def test_timeout_handling(self):
        with patch(
            "app.services.satellite_service._fetch_csv",
            side_effect=httpx.TimeoutException("timed out"),
        ):
            records, warnings = satellite_service.fetch_iss()
        assert len(records) == 0
        assert any("timed out" in w.lower() for w in warnings)

    def test_connection_error(self):
        with patch(
            "app.services.satellite_service._fetch_csv",
            side_effect=httpx.ConnectError("connection refused"),
        ):
            records, warnings = satellite_service.fetch_iss()
        assert len(records) == 0
        assert any("network error" in w.lower() for w in warnings)

    def test_http_403(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 403
        with patch(
            "app.services.satellite_service._fetch_csv",
            side_effect=httpx.HTTPStatusError(
                "Forbidden", request=MagicMock(), response=mock_resp
            ),
        ):
            records, warnings = satellite_service.fetch_iss()
        assert len(records) == 0
        assert any("403" in w for w in warnings)

    def test_http_429(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        with patch(
            "app.services.satellite_service._fetch_csv",
            side_effect=httpx.HTTPStatusError(
                "Too Many Requests", request=MagicMock(), response=mock_resp
            ),
        ):
            records, warnings = satellite_service.fetch_iss()
        assert len(records) == 0
        assert any("429" in w for w in warnings)

    def test_http_500(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        with patch(
            "app.services.satellite_service._fetch_csv",
            side_effect=httpx.HTTPStatusError(
                "Server Error", request=MagicMock(), response=mock_resp
            ),
        ):
            records, warnings = satellite_service.fetch_iss()
        assert len(records) == 0
        assert any("500" in w or "server error" in w.lower() for w in warnings)


# ---------------------------------------------------------------------------
# 9. Cache functionality
# ---------------------------------------------------------------------------

class TestCaching:
    def test_cache_returns_same_data(self):
        """Second call should return cached data without hitting the network."""
        call_count = 0

        def counting_fetch(url):
            nonlocal call_count
            call_count += 1
            return SAMPLE_CSV

        with patch("app.services.satellite_service._fetch_csv", side_effect=counting_fetch):
            recs1, _ = satellite_service.get_iss()
            recs2, _ = satellite_service.get_iss()

        assert call_count == 1
        assert len(recs1) == len(recs2)

    def test_stale_cache_on_failure(self):
        """If refresh fails, stale cached data is returned with a warning."""
        with patch("app.services.satellite_service._fetch_csv", return_value=SAMPLE_CSV):
            satellite_service.get_iss()

        # Expire the cache manually
        entry = satellite_service._cache[SatelliteCategory.ISS]
        entry.last_retrieved_at = datetime.now(timezone.utc) - timedelta(hours=3)

        with patch(
            "app.services.satellite_service._fetch_csv",
            side_effect=httpx.TimeoutException("timeout"),
        ):
            recs, warnings = satellite_service.get_iss()

        assert len(recs) > 0
        assert recs[0].freshness == DataFreshness.STALE
        assert any("stale" in w.lower() for w in warnings)

    def test_force_refresh_blocked_by_interval(self):
        """Force refresh should be blocked if the minimum interval hasn't elapsed."""
        with patch("app.services.satellite_service._fetch_csv", return_value=SAMPLE_CSV):
            satellite_service.get_iss()
            _, warnings = satellite_service.get_iss(force=True)

        assert any("blocked" in w.lower() for w in warnings)


# ---------------------------------------------------------------------------
# 10. Correct UTC timestamps
# ---------------------------------------------------------------------------

class TestTimestamps:
    def test_retrieved_at_is_utc(self):
        with patch("app.services.satellite_service._fetch_csv", return_value=SAMPLE_CSV):
            recs, _ = satellite_service.get_iss()

        assert len(recs) > 0
        for rec in recs:
            assert rec.retrieved_at.tzinfo is not None
            assert rec.retrieved_at.tzinfo == timezone.utc

    def test_epoch_differs_from_retrieved_at(self):
        """EPOCH (from orbital elements) must not equal retrieved_at."""
        with patch("app.services.satellite_service._fetch_csv", return_value=SAMPLE_CSV):
            recs, _ = satellite_service.get_iss()

        for rec in recs:
            assert rec.epoch is not None
            assert rec.epoch != str(rec.retrieved_at)


# ---------------------------------------------------------------------------
# 11. Skyfield OMM parsing via EarthSatellite.from_omm() (mocked data)
# ---------------------------------------------------------------------------

class TestSkyfieldParsing:
    def test_skyfield_from_omm_loads_all_categories(self):
        """Verify EarthSatellite.from_omm() parses ISS, Starlink, and debris."""
        ts = sf_load.timescale(builtin=True)

        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            recs, warnings, _ = satellite_service.get_all_satellites()

        assert len(recs) == 3
        assert warnings == []
        for rec in recs:
            assert rec.skyfield_valid is True
            sat = EarthSatellite.from_omm(ts, rec.raw_omm)
            assert sat is not None
            assert sat.name == rec.object_name
            assert sat.model.satnum == rec.norad_cat_id


# ---------------------------------------------------------------------------
# Summary endpoint
# ---------------------------------------------------------------------------

class TestSummaryEndpoint:
    def test_summary_returns_counts(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            response = client.get("/api/satellites/summary")
        assert response.status_code == 200
        data = response.json()
        assert data["total_tracked"] == 3
        assert data["iss_count"] == 1
        assert data["starlink_count"] == 1
        assert data["debris_count"] == 1
        assert data["last_retrieved_at"] is not None


class TestHardenedProviderAndCSV:
    def test_concurrent_category_requests_single_download(self):
        calls = 0

        def slow_fetch(url: str) -> str:
            nonlocal calls
            calls += 1
            return SAMPLE_CSV

        with patch("app.services.satellite_service._fetch_csv", side_effect=slow_fetch):
            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(lambda _: satellite_service.get_iss(), range(6)))

        assert calls == 1
        assert all(len(recs) == 1 for recs, _ in results)

    def test_force_refresh_blocked_during_failure_cooldown(self):
        calls = 0

        def failing_fetch(url: str) -> str:
            nonlocal calls
            calls += 1
            raise httpx.TimeoutException("timeout")

        with patch("app.services.satellite_service._fetch_csv", side_effect=failing_fetch):
            satellite_service.get_iss()
            recs, warns = satellite_service.get_iss(force=True)

        assert calls == 1
        assert recs == []
        assert any("cooldown" in w.lower() for w in warns)

    def test_retry_after_respected_on_429(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.headers = {"Retry-After": "900"}
        with patch(
            "app.services.satellite_service._fetch_csv",
            side_effect=httpx.HTTPStatusError(
                "Too Many Requests", request=MagicMock(), response=mock_resp
            ),
        ):
            _, warns = satellite_service.get_iss()

        assert any("Retry-After: 900s" in w for w in warns)
        assert satellite_service._cache[SatelliteCategory.ISS].cooldown_seconds >= 900

    def test_debris_does_not_fallback_on_403_or_429(self):
        for code in (403, 429):
            satellite_service.reset_cache()
            called_urls = []

            def fail_with_code(url: str) -> str:
                called_urls.append(url)
                resp = MagicMock()
                resp.status_code = code
                resp.headers = {}
                raise httpx.HTTPStatusError(f"HTTP {code}", request=MagicMock(), response=resp)

            with patch("app.services.satellite_service._fetch_csv", side_effect=fail_with_code):
                recs, _ = satellite_service.fetch_debris()

            assert recs == []
            assert len(called_urls) == 1

    def test_non_finite_csv_and_non_positive_norad_id(self):
        bad_csv = (
            OMM_CSV_HEADER
            + "ZERO_ID,1998-067A,2024-06-15T10:30:00.000000,15.5,0.001,51.6,290.1,123.4,200.9,0,U,0,999,45678,0.0001,0.0001,0\n"
            + "NEG_ID,1998-067A,2024-06-15T10:30:00.000000,15.5,0.001,51.6,290.1,123.4,200.9,0,U,-5,999,45678,0.0001,0.0001,0\n"
            + "NAN_SAT,1998-067A,2024-06-15T10:30:00.000000,15.5,NaN,inf,290.1,123.4,200.9,0,U,25544,999,45678,0.0001,0.0001,0\n"
        )
        records, warnings = satellite_service._parse_csv(bad_csv, SatelliteCategory.ISS, "test")
        assert len(records) == 1
        assert records[0].norad_cat_id == 25544
        assert records[0].eccentricity is None
        assert records[0].inclination is None
        assert records[0].skyfield_valid is False
        assert any("non-finite" in w.lower() for w in warnings)

    def test_duplicate_norad_ids_resolved_by_latest_epoch(self):
        dup_csv = (
            OMM_CSV_HEADER
            + "ISS (ZARYA),1998-067A,2024-06-14T10:30:00.000000,15.49,0.0006,51.64,290.1,123.4,200.9,0,U,25544,999,45678,0.00003,0.0001,0\n"
            + "ISS (ZARYA),1998-067A,2024-06-15T10:30:00.000000,15.50,0.0006,51.64,290.1,123.4,200.9,0,U,25544,999,45679,0.00003,0.0001,0\n"
        )
        records, warnings = satellite_service._parse_csv(dup_csv, SatelliteCategory.ISS, "test")
        assert len(records) == 1
        assert records[0].epoch == "2024-06-15T10:30:00.000000"
        assert any("duplicate norad_cat_id" in w.lower() for w in warnings)

    def test_success_warnings_preserved_across_cached_hits(self):
        rows = [
            f"STARLINK-{i},2019-074A,2024-06-15T08:00:00.000000,15.063,0.00015,53.05,100.0,80.0,280.0,0,U,{44700 + i},999,12345,0.00022,0,0"
            for i in range(15)
        ]
        big_starlink = OMM_CSV_HEADER + "\n".join(rows) + "\n"
        with patch("app.services.satellite_service._fetch_csv", return_value=big_starlink):
            recs1, warns1 = satellite_service.get_starlink()
            recs2, warns2 = satellite_service.get_starlink()

        assert len(recs1) == 10
        assert len(recs2) == 10
        assert any("trimmed" in w.lower() for w in warns1)
        assert warns2 == warns1


class TestPersistentSQLiteCache:
    def test_save_and_restore_across_simulated_restart(self, tmp_path):
        db_file = tmp_path / "kessler_test.db"
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_file)):
            with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
                recs, _, _ = satellite_service.get_all_satellites()
                assert len(recs) == 3
                original_retrieved = satellite_service.get_last_retrieved_at()

            satellite_service.reset_cache(clear_persistent=False)
            assert satellite_service.get_summary()["total_tracked"] == 0

            warns = satellite_service.load_persisted_cache()
            assert warns == []
            assert satellite_service.get_summary()["total_tracked"] == 3
            assert satellite_service.get_last_retrieved_at() == original_retrieved
            restored_iss = satellite_service.get_satellite_by_norad_id(25544)
            assert restored_iss is not None
            assert restored_iss.epoch == "2024-06-15T10:30:00.000000"
            assert satellite_service.get_data_source_status("iss") == "persisted"

    def test_refresh_interval_and_cooldown_persist_across_restarts(self, tmp_path):
        db_file = tmp_path / "kessler_cooldown.db"
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_file)):
            with patch("app.services.satellite_service._fetch_csv", return_value=SAMPLE_CSV):
                satellite_service.get_iss()

            mock_resp = MagicMock()
            mock_resp.status_code = 429
            mock_resp.headers = {"Retry-After": "600"}
            with patch(
                "app.services.satellite_service._fetch_csv",
                side_effect=httpx.HTTPStatusError("429", request=MagicMock(), response=mock_resp),
            ):
                satellite_service.get_starlink()

            satellite_service.reset_cache(clear_persistent=False)
            satellite_service.load_persisted_cache()

            calls = 0

            def should_not_call(url: str) -> str:
                nonlocal calls
                calls += 1
                return SAMPLE_CSV

            with patch("app.services.satellite_service._fetch_csv", side_effect=should_not_call):
                iss_recs, iss_warns = satellite_service.get_iss(force=True)
                starlink_recs, starlink_warns = satellite_service.get_starlink(force=True)

            assert calls == 0
            assert len(iss_recs) == 1
            assert any("minimum" in w.lower() for w in iss_warns)
            assert starlink_recs == []
            assert any("cooldown" in w.lower() for w in starlink_warns)

    def test_non_blocking_background_refresh_and_failed_refresh_preserves_db(self, tmp_path):
        db_file = tmp_path / "kessler_bg.db"
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_file)):
            with patch("app.services.satellite_service._fetch_csv", return_value=SAMPLE_CSV):
                satellite_service.get_iss()

            entry = satellite_service._cache[SatelliteCategory.ISS]
            entry.last_retrieved_at = datetime.now(timezone.utc) - timedelta(hours=3)

            for code in (403, 429, 503):
                entry.last_failed_at = None
                resp_obj = MagicMock()
                resp_obj.status_code = code
                resp_obj.headers = {}
                with patch(
                    "app.services.satellite_service._fetch_csv",
                    side_effect=httpx.HTTPStatusError(f"HTTP {code}", request=MagicMock(), response=resp_obj),
                ):
                    recs, warns = satellite_service.get_iss()
                    satellite_service.shutdown_background_tasks(timeout_seconds=2.0)
                    satellite_service._shutdown_event.clear()

                assert len(recs) == 1
                assert recs[0].norad_cat_id == 25544
                assert any("stale" in w.lower() for w in warns)

            satellite_service.reset_cache(clear_persistent=False)
            satellite_service.load_persisted_cache()
            assert satellite_service.get_summary()["iss_count"] == 1

    def test_celestrak_not_updated_retains_cache(self, tmp_path):
        db_file = tmp_path / "kessler_not_updated.db"
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_file)):
            with patch("app.services.satellite_service._fetch_csv", return_value=SAMPLE_CSV):
                satellite_service.get_iss()

            entry = satellite_service._cache[SatelliteCategory.ISS]
            entry.last_retrieved_at = datetime.now(timezone.utc) - timedelta(hours=3)
            with patch(
                "app.services.satellite_service._fetch_csv",
                return_value="GP data has not updated since last query",
            ):
                recs, warns = satellite_service.get_iss(force=True)
            assert len(recs) == 1
            assert any("not updated" in w.lower() for w in warns)

    def test_corrupt_db_and_storage_failure_handled_gracefully(self, tmp_path):
        corrupt_db = tmp_path / "corrupt.db"
        corrupt_db.write_bytes(b"this is not a valid sqlite database")
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(corrupt_db)):
            warns = satellite_service.load_persisted_cache()
            assert any("could not be read" in w.lower() for w in warns)

        bad_path = tmp_path / "as_file_not_dir"
        bad_path.write_text("blocker", encoding="utf-8")
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(bad_path / "sub.db")):
            with patch("app.services.satellite_service._fetch_csv", return_value=SAMPLE_CSV):
                recs, warns = satellite_service.get_iss()
            assert len(recs) == 1
            assert any("persistent cache save error" in w.lower() for w in warns)

    def test_export_import_and_offline_demonstration_mode(self, tmp_path):
        db_file = tmp_path / "kessler_demo.db"
        export_file = tmp_path / "demo_snapshot.json"
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_file)):
            with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
                satellite_service.get_all_satellites()
            exported = satellite_service.export_dataset(export_file)
            assert exported["total_records"] == 3

            satellite_service.reset_cache(clear_persistent=True)
            imported_count, import_warns = satellite_service.import_dataset(export_file, mark_as_demonstration=True)
            assert imported_count == 3
            assert import_warns == []
            assert satellite_service.get_data_source_status() == "demonstration"

            with patch.object(satellite_service, "KESSLER_OFFLINE_MODE", True):
                with patch("app.services.satellite_service._fetch_csv", side_effect=AssertionError("Network disabled")):
                    resp = client.get("/api/satellites")
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["total"] == 3
                    assert data["offline_mode"] is True
                    assert data["data_source_status"] == "demonstration"
                    assert any("offline mode" in w.lower() for w in data["warnings"])

    def test_missing_cache_in_offline_mode(self, tmp_path):
        db_file = tmp_path / "empty_offline.db"
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_file)):
            with patch.object(satellite_service, "KESSLER_OFFLINE_MODE", True):
                with patch("app.services.satellite_service._fetch_csv", side_effect=AssertionError("Network disabled")):
                    recs, warns, _ = satellite_service.get_all_satellites()
                    assert recs == []
                    assert any("offline mode" in w.lower() for w in warns)

    def test_patch_object_db_path_precedence_over_initial_env(self, tmp_path):
        isolated_db = tmp_path / "patched_isolated.db"
        with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(isolated_db)):
            resolved = satellite_service._get_db_path()
            assert resolved == isolated_db


# ---------------------------------------------------------------------------
# Live integration tests (skipped by default — run with: pytest -m live)
# ---------------------------------------------------------------------------

@pytest.mark.live
class TestLiveIntegration:
    """
    These tests hit the real CelesTrak API.

    Run with:  pytest tests/ -v -m live

    They verify that actual satellite data can be downloaded, parsed,
    and loaded into Skyfield via EarthSatellite.from_omm().
    """

    def test_live_iss_fetch_and_skyfield(self):
        satellite_service.reset_cache()
        records, warnings = satellite_service.fetch_iss()
        print(f"\nISS records: {len(records)}, warnings: {warnings}")
        assert len(records) >= 1, f"Expected ISS data, got warnings: {warnings}"
        assert records[0].norad_cat_id == 25544
        assert records[0].skyfield_valid is True
        ts = sf_load.timescale(builtin=True)
        sat = EarthSatellite.from_omm(ts, records[0].raw_omm)
        assert sat.model.satnum == 25544

    def test_live_starlink_fetch_and_skyfield(self):
        satellite_service.reset_cache()
        records, warnings = satellite_service.fetch_starlink()
        print(f"\nStarlink records: {len(records)}, warnings: {warnings}")
        assert len(records) >= 1, f"Expected Starlink data, got warnings: {warnings}"
        ts = sf_load.timescale(builtin=True)
        for rec in records:
            assert rec.skyfield_valid is True
            EarthSatellite.from_omm(ts, rec.raw_omm)

    def test_live_debris_fetch_and_skyfield(self):
        satellite_service.reset_cache()
        records, warnings = satellite_service.fetch_debris()
        print(f"\nDebris records: {len(records)}, warnings: {warnings}")
        assert len(records) >= 1, f"Expected Cosmos 2251 debris data, got warnings: {warnings}"
        ts = sf_load.timescale(builtin=True)
        for rec in records[:10]:
            if rec.skyfield_valid:
                EarthSatellite.from_omm(ts, rec.raw_omm)
