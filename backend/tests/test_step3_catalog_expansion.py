from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app import config
from app.models.satellite import DataFreshness, SatelliteCategory, SatelliteRecord
from app.services import satellite_service


def _make_rec(
    norad_id: int,
    cat: SatelliteCategory,
    *,
    epoch: str = "2026-12-08T06:00:00.000000",
    skyfield_valid: bool = True,
) -> SatelliteRecord:
    return SatelliteRecord(
        object_name=f"OBJ-{norad_id}",
        norad_cat_id=norad_id,
        object_id=f"2026-{norad_id:05d}A",
        category=cat,
        epoch=epoch,
        inclination=51.6,
        eccentricity=0.001,
        ra_of_asc_node=10.0,
        arg_of_pericenter=20.0,
        mean_anomaly=30.0,
        mean_motion=15.5,
        bstar=0.0001,
        retrieved_at=datetime(2026, 12, 8, 6, 0, 0, tzinfo=timezone.utc),
        source_provider="celestrak",
        source_category="synthetic",
        freshness=DataFreshness.FRESH,
        skyfield_valid=skyfield_valid,
        raw_omm={
            "OBJECT_NAME": f"OBJ-{norad_id}",
            "OBJECT_ID": f"2026-{norad_id:05d}A",
            "EPOCH": epoch,
            "MEAN_MOTION": 15.5,
            "ECCENTRICITY": 0.001,
            "INCLINATION": 51.6,
            "RA_OF_ASC_NODE": 10.0,
            "ARG_OF_PERICENTER": 20.0,
            "MEAN_ANOMALY": 30.0,
            "EPHEMERIS_TYPE": 0,
            "CLASSIFICATION_TYPE": "U",
            "NORAD_CAT_ID": norad_id,
            "ELEMENT_SET_NO": 999,
            "REV_AT_EPOCH": 100,
            "BSTAR": 0.0001,
            "MEAN_MOTION_DOT": 0.0,
            "MEAN_MOTION_DDOT": 0.0,
        },
    )


def test_step3_config_validation(monkeypatch):
    monkeypatch.setattr(config, "STARLINK_SAMPLE_SIZE", 501)
    with pytest.raises(ValueError, match="STARLINK_SAMPLE_SIZE"):
        config.validate_config()

    monkeypatch.setattr(config, "STARLINK_SAMPLE_SIZE", 500)
    monkeypatch.setattr(config, "CATALOG_MAX_OBJECTS", 2001)
    with pytest.raises(ValueError, match="CATALOG_MAX_OBJECTS"):
        config.validate_config()

    monkeypatch.setattr(config, "CATALOG_MAX_OBJECTS", 2000)
    monkeypatch.setattr(config, "CATALOG_SELECTION_STRATEGY", "random")
    with pytest.raises(ValueError, match="CATALOG_SELECTION_STRATEGY"):
        config.validate_config()

    monkeypatch.setattr(config, "CATALOG_SELECTION_STRATEGY", "deterministic_nested")
    monkeypatch.setattr(config, "CELESTRAK_DEBRIS_GROUPS", ())
    with pytest.raises(ValueError, match="CELESTRAK_DEBRIS_GROUPS"):
        config.validate_config()

    monkeypatch.setattr(config, "CELESTRAK_DEBRIS_GROUPS", ("cosmos-2251-debris",))
    config.validate_config()


def test_deterministic_nested_selection_1000_1500_2000_and_pair_counts(monkeypatch):
    # Master pool: 1 ISS, 600 Starlink, 1600 Debris (with 1 invalid + 1 cross-category dup)
    iss_pool = [_make_rec(25544, SatelliteCategory.ISS)]
    sl_pool = [_make_rec(40000 + i, SatelliteCategory.STARLINK) for i in range(600, 0, -1)]
    deb_pool = [_make_rec(60000 + i, SatelliteCategory.DEBRIS) for i in range(1600, 0, -1)]
    deb_pool.append(_make_rec(25544, SatelliteCategory.DEBRIS))  # cross-category dup of ISS
    deb_pool.append(_make_rec(99999, SatelliteCategory.DEBRIS, skyfield_valid=False))  # invalid

    raw_by_cat = {
        SatelliteCategory.ISS: iss_pool,
        SatelliteCategory.STARLINK: sl_pool,
        SatelliteCategory.DEBRIS: deb_pool,
    }

    monkeypatch.setattr(config, "CATALOG_SELECTION_STRATEGY", "deterministic_nested")
    monkeypatch.setattr(config, "STARLINK_SAMPLE_SIZE", 500)
    monkeypatch.setattr(config, "DEBRIS_SAMPLE_SIZE", 0)

    selected_sets = {}
    for target in (1000, 1500, 2000):
        monkeypatch.setattr(config, "CATALOG_MAX_OBJECTS", target)
        sel, warns = satellite_service.select_deterministic_catalog(raw_by_cat)
        ids = [r.norad_cat_id for c in (SatelliteCategory.ISS, SatelliteCategory.STARLINK, SatelliteCategory.DEBRIS) for r in sel[c]]
        assert len(ids) == target
        assert len(set(ids)) == target
        assert 25544 in [r.norad_cat_id for r in sel[SatelliteCategory.ISS]]
        assert 99999 not in ids
        # Verify deterministic ascending order within each category
        for c in (SatelliteCategory.ISS, SatelliteCategory.STARLINK, SatelliteCategory.DEBRIS):
            c_ids = [r.norad_cat_id for r in sel[c]]
            assert c_ids == sorted(c_ids)
        # Verify exact unrestricted all-pairs count formula N*(N-1)/2
        expected_pairs = target * (target - 1) // 2
        assert (target, expected_pairs) in ((1000, 499500), (1500, 1124250), (2000, 1999000))
        selected_sets[target] = set(ids)
        assert any("Excluded 1 records" in w for w in warns)
        assert any("cross-category duplicate" in w for w in warns)

    assert selected_sets[1000].issubset(selected_sets[1500])
    assert selected_sets[1500].issubset(selected_sets[2000])


def test_quota_redistribution_and_insufficient_records(monkeypatch):
    raw_by_cat = {
        SatelliteCategory.ISS: [_make_rec(25544, SatelliteCategory.ISS)],
        SatelliteCategory.STARLINK: [_make_rec(40001 + i, SatelliteCategory.STARLINK) for i in range(5)],
        SatelliteCategory.DEBRIS: [_make_rec(60001 + i, SatelliteCategory.DEBRIS) for i in range(20)],
    }
    monkeypatch.setattr(config, "CATALOG_SELECTION_STRATEGY", "deterministic_nested")
    monkeypatch.setattr(config, "STARLINK_SAMPLE_SIZE", 500)
    monkeypatch.setattr(config, "DEBRIS_SAMPLE_SIZE", 0)
    monkeypatch.setattr(config, "CATALOG_MAX_OBJECTS", 15)

    # 1 ISS + 5 Starlink + 9 Debris = 15 (Debris absorbs remaining quota)
    sel, warns = satellite_service.select_deterministic_catalog(raw_by_cat)
    assert len(sel[SatelliteCategory.ISS]) == 1
    assert len(sel[SatelliteCategory.STARLINK]) == 5
    assert len(sel[SatelliteCategory.DEBRIS]) == 9
    assert not warns

    # Request more than available (26 available vs 50 requested)
    monkeypatch.setattr(config, "CATALOG_MAX_OBJECTS", 50)
    sel_short, warns_short = satellite_service.select_deterministic_catalog(raw_by_cat)
    total = sum(len(v) for v in sel_short.values())
    assert total == 26
    assert any("Requested catalog size 50, but only 26" in w for w in warns_short)


def test_bounded_retry_and_multi_group_debris_partial_failure(monkeypatch):
    monkeypatch.setattr(config, "CELESTRAK_MAX_RETRIES", 2)
    monkeypatch.setattr(config, "CELESTRAK_DEBRIS_GROUPS", ("cosmos-2251-debris", "fengyun-1c-debris"))
    monkeypatch.setattr(config, "CATALOG_SELECTION_STRATEGY", "deterministic_nested")

    csv_header = "OBJECT_NAME,OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,EPHEMERIS_TYPE,CLASSIFICATION_TYPE,NORAD_CAT_ID,ELEMENT_SET_NO,REV_AT_EPOCH,BSTAR,MEAN_MOTION_DOT,MEAN_MOTION_DDOT\n"
    row_a = "COSMOS 2251 DEB,1993-036A,2026-12-08T06:00:00.000000,14.3,0.002,74.0,10.0,20.0,30.0,0,U,34454,999,100,0.0001,0.0,0.0\n"

    calls = {"cosmos": 0, "fengyun": 0}

    def fake_fetch(url: str) -> str:
        if "cosmos-2251-debris" in url:
            calls["cosmos"] += 1
            if calls["cosmos"] == 1:
                raise httpx.TimeoutException("transient timeout")
            return csv_header + row_a
        calls["fengyun"] += 1
        req = httpx.Request("GET", url)
        resp = httpx.Response(429, request=req, headers={"Retry-After": "120"})
        raise httpx.HTTPStatusError("rate limited", request=req, response=resp)

    with patch.object(satellite_service, "_fetch_csv", side_effect=fake_fetch):
        with patch("app.services.satellite_service.time.sleep"):
            recs, warns, retry_after, not_upd = satellite_service._fetch_debris_with_meta()

    # Transient timeout retried once and succeeded; 429 was NOT retried
    assert calls["cosmos"] == 2
    assert calls["fengyun"] == 1
    assert len(recs) == 1
    assert recs[0].norad_cat_id == 34454
    assert any("429" in w for w in warns)


def test_dataset_cache_token_changes_with_catalog_config(monkeypatch, tmp_path):
    db_file = tmp_path / "tok.db"
    monkeypatch.setattr(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_file))
    monkeypatch.setattr(satellite_service, "KESSLER_OFFLINE_MODE", True)
    satellite_service.reset_cache(clear_persistent=False)

    retrieved = datetime(2026, 12, 8, 6, 0, 0, tzinfo=timezone.utc)
    for cat, rec in (
        (SatelliteCategory.ISS, _make_rec(25544, SatelliteCategory.ISS)),
        (SatelliteCategory.STARLINK, _make_rec(40001, SatelliteCategory.STARLINK)),
        (SatelliteCategory.DEBRIS, _make_rec(60001, SatelliteCategory.DEBRIS)),
    ):
        entry = satellite_service._CacheEntry()
        entry.records = [rec]
        entry.last_retrieved_at = retrieved
        entry.freshness = DataFreshness.FRESH
        entry.data_origin = satellite_service.DataSourceStatus.PERSISTED
        satellite_service._save_category_success_to_db(cat, entry)
    satellite_service.load_persisted_cache()

    monkeypatch.setattr(config, "CATALOG_SELECTION_STRATEGY", "legacy")
    monkeypatch.setattr(config, "CATALOG_MAX_OBJECTS", 0)
    tok1 = satellite_service.get_dataset_cache_token()

    monkeypatch.setattr(config, "CATALOG_SELECTION_STRATEGY", "deterministic_nested")
    monkeypatch.setattr(config, "CATALOG_MAX_OBJECTS", 1000)
    tok2 = satellite_service.get_dataset_cache_token()

    monkeypatch.setattr(config, "CATALOG_MAX_OBJECTS", 1500)
    tok3 = satellite_service.get_dataset_cache_token()

    assert tok1 is not None and tok2 is not None and tok3 is not None
    assert tok1 != tok2
    assert tok2 != tok3


def test_predicted_decay_backfills_catalog_and_keeps_explicit_imports(monkeypatch):
    from app.services import collision_service, import_service

    monkeypatch.setattr(config, "CATALOG_MAX_OBJECTS", 3)
    cat = SatelliteCategory
    bad = _make_rec(48554, cat.STARLINK, epoch="2026-11-19T14:27:04.000896")
    bad.retrieved_at = datetime(2026, 12, 14, 12, 15, 41, tzinfo=timezone.utc)
    bad.raw_omm.update(
        MEAN_MOTION=15.82446505, ECCENTRICITY=.00019651, INCLINATION=53.1588,
        RA_OF_ASC_NODE=13.6637, ARG_OF_PERICENTER=51.8824, MEAN_ANOMALY=308.2376,
        BSTAR=.0029829482, MEAN_MOTION_DOT=.00685232,
    )
    target = _make_rec(47379, cat.STARLINK)
    pools = {
        cat.ISS: [_make_rec(25544, cat.ISS)],
        cat.STARLINK: [bad, target],
        cat.DEBRIS: [_make_rec(30000, cat.DEBRIS), target],
    }
    selected, warnings = satellite_service.select_deterministic_catalog(pools)
    assert any("48554" in w and "decay" in w for w in warnings)
    assert selected[cat.STARLINK] == [target]
    assert [r.norad_cat_id for r in selected[cat.DEBRIS]] == [30000]

    # Explicit imports remain accountable even if unsuitable as representatives.
    import_service.overlay(selected, [
        r.model_copy(update={"imported": True})
        for r in (target, bad, _make_rec(57197, cat.PAYLOAD))
    ])
    records, pairs, available, *_ = collision_service._select_objects_and_pairs(
        collision_service.ScreeningMode.SINGLE_VS_ALL, selected, {}, {}, 47379, None,
    )
    assert available == len(records) == 5
    assert len(pairs) == 4
    assert {(records[a].norad_cat_id, records[b].norad_cat_id) for a, b in pairs} == {
        (25544, 47379), (30000, 47379), (47379, 48554), (47379, 57197),
    }
