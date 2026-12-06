import os
from datetime import datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.models.satellite import DataFreshness, DataSourceStatus, SatelliteCategory, SatelliteRecord
from app.services import satellite_service


def test_health_readiness_cors_and_request_size_limit(tmp_path, monkeypatch):
    db_file = tmp_path / "ready_test.db"
    monkeypatch.setenv("KESSLER_CACHE_DB_PATH", str(db_file))
    monkeypatch.setenv("KESSLER_OFFLINE_MODE", "1")
    satellite_service.reset_cache(clear_persistent=False)

    with patch.dict(os.environ, {"KESSLER_SKIP_PRELOAD": "1", "KESSLER_OFFLINE_MODE": "1"}):
        with TestClient(app) as client:
            r_root = client.get("/")
            assert r_root.status_code == 200
            assert r_root.json()["status"] == "operational"

            r_health = client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "operational"

            with patch.object(satellite_service, "get_summary", return_value={"total_tracked": 0}):
                with patch.object(satellite_service, "_is_offline_mode", return_value=True):
                    r_not_ready = client.get("/ready")
                    assert r_not_ready.status_code == 503

            with patch.object(satellite_service, "get_summary", return_value={"total_tracked": 592}):
                with patch.object(satellite_service, "_is_offline_mode", return_value=True):
                    r_ready = client.get("/ready")
                    assert r_ready.status_code == 200
                    assert r_ready.json()["status"] == "ready"
                    assert r_ready.json()["total_tracked"] == 592

            r_big = client.post(
                "/api/ai/chat",
                content="x" * (config.KESSLER_MAX_REQUEST_BODY_BYTES + 128),
                headers={"Content-Type": "application/json"},
            )
            assert r_big.status_code == 413

    assert config._parse_cors_origins("https://a.example, https://b.example") == [
        "https://a.example",
        "https://b.example",
    ]


def test_sqlite_wal_busy_timeout_and_atomic_recovery(tmp_path, monkeypatch):
    db_file = tmp_path / "wal_test.db"
    monkeypatch.setenv("KESSLER_CACHE_DB_PATH", str(db_file))
    satellite_service.reset_cache(clear_persistent=False)

    conn = satellite_service._open_db()
    try:
        timeout_val = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert timeout_val == 5000
        assert str(journal_mode).lower() == "wal"
    finally:
        conn.close()

    now_t = datetime.now(timezone.utc)
    rec = SatelliteRecord(
        object_name="ISS (ZARYA)",
        norad_cat_id=25544,
        object_id="1998-067A",
        category=SatelliteCategory.ISS,
        epoch="2026-11-28T04:00:00Z",
        inclination=51.64,
        eccentricity=0.0005,
        ra_of_asc_node=10.0,
        arg_of_pericenter=20.0,
        mean_anomaly=30.0,
        mean_motion=15.5,
        bstar=0.0001,
        retrieved_at=now_t,
        source_provider="celestrak",
        source_category="CATNR_25544",
        freshness=DataFreshness.FRESH,
        skyfield_valid=True,
        raw_omm={},
    )
    entry = satellite_service._CacheEntry()
    entry.records = [rec]
    entry.last_retrieved_at = now_t
    entry.freshness = DataFreshness.FRESH
    entry.data_origin = DataSourceStatus.PERSISTED
    entry.last_failed_at = None
    entry.cooldown_seconds = 300
    entry.last_error_warnings = []
    entry.last_success_warnings = []
    err = satellite_service._save_category_success_to_db(SatelliteCategory.ISS, entry)
    assert err is None

    satellite_service.reset_cache(clear_persistent=False)
    load_warnings = satellite_service.load_persisted_cache()
    assert load_warnings == []
    loaded = satellite_service.get_satellite_by_norad_id(25544)
    assert loaded is not None
    assert loaded.object_name == "ISS (ZARYA)"
    satellite_service.reset_cache(clear_persistent=False)


def test_app_startup_without_optional_rag_dependencies(tmp_path):
    import subprocess
    import sys

    db_file = tmp_path / "no_rag_test.db"
    backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    script = "\n".join(
        [
            "import importlib.abc, os, sys",
            f"sys.path.insert(0, {backend_root!r})",
            "BLOCK = {'torch', 'sentence_transformers', 'transformers', 'chromadb', 'safetensors', 'tokenizers', 'pypdf', 'bs4'}",
            "class Blocker(importlib.abc.MetaPathFinder):",
            "    def find_spec(self, name, path, target=None):",
            "        if name.split('.')[0] in BLOCK:",
            "            raise ImportError(f'Simulated missing optional dependency: {name}')",
            "sys.meta_path.insert(0, Blocker())",
            "from fastapi.testclient import TestClient",
            "from app.main import app",
            "with TestClient(app) as client:",
            "    assert client.get('/health').status_code == 200",
            "    assert client.get('/api/satellites/summary').status_code == 200",
            "    assert client.get('/api/knowledge/status').status_code == 200",
        ]
    )
    env = os.environ.copy()
    env.update(
        {
            "KESSLER_OFFLINE_MODE": "1",
            "KESSLER_SKIP_PRELOAD": "1",
            "KESSLER_CACHE_DB_PATH": str(db_file),
            "AI_ENABLED": "0",
        }
    )
    res = subprocess.run([sys.executable, "-c", script], cwd=backend_root, env=env, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, f"stderr={res.stderr}"
