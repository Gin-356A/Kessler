"""Offline regression checks for exact coarse propagation and rolling state reuse."""
from datetime import timedelta

import numpy as np

from app import config
from app.services import sentinel_states as cache
from benchmarks.hybrid import (START, catalog, cs, engine, ScreeningMode,
                               SatelliteCategory, DataSourceStatus)


def grid(offset=0, n=280):
    return [START + timedelta(minutes=i + offset, microseconds=123456) for i in range(n)]


def equal(actual, expected):
    for a, b in zip(actual[:3], expected[:3]):
        np.testing.assert_array_equal(a, b)
    assert actual[3] == expected[3]


def test_sgp4_parity(monkeypatch):
    records = catalog(24)
    records[1].raw_omm.update(MEAN_MOTION=1.0027, ECCENTRICITY=.001)
    records[2].raw_omm.update(MEAN_MOTION=2.006, ECCENTRICITY=.65)
    times = grid(n=1441)
    for invalid in (False, True):
        if invalid:
            records[-1].raw_omm["ECCENTRICITY"] = 1.2
        monkeypatch.setattr(config, "FAST_SGP4", False)
        expected = cs._propagate_window(records, times)
        assert expected[2][:3].all()
        monkeypatch.setattr(config, "FAST_SGP4", True)
        equal(cs._propagate_window(records, times), expected)


def test_pair_order(monkeypatch):
    records = catalog(150)
    for i, r in enumerate(records):
        r.category = SatelliteCategory.STARLINK if i % 2 else SatelliteCategory.DEBRIS
    cats = {c: [r for r in records if r.category == c] for c in SatelliteCategory}
    args = (ScreeningMode.SATELLITES_VS_DEBRIS, cats, {},
            {c: DataSourceStatus.PERSISTED for c in cats}, None, None)
    monkeypatch.setattr(config, "FAST_SCREENING", False)
    expected = cs._select_objects_and_pairs(*args)
    monkeypatch.setattr(config, "FAST_SCREENING", True)
    actual = cs._select_objects_and_pairs(*args)
    assert isinstance(actual[1], np.ndarray)
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[0] == expected[0] and actual[2:] == expected[2:]


def test_overlap(monkeypatch):
    monkeypatch.setattr(cache.compute_metrics, "memory", lambda: (8192, 4096))
    monkeypatch.setattr(config, "SENTINEL_STATE_CACHE_MIB", 1)
    cache.clear()
    records = catalog(12)

    def check(times, hits):
        job = engine.Job("sentinel", "cpu")
        actual = cache.window(records, times, job, cs._propagate_window)
        equal(actual, cs._propagate_window(records, times))
        assert job.reused_states == hits

    check(grid(), 0)
    check(grid(5), 275 * 12)
    records.reverse()
    records[0].raw_omm["MEAN_ANOMALY"] += 1
    check(grid(5), 280 * 11)
    check([t + timedelta(microseconds=1) for t in grid(5)], 0)
    check(grid()[::2], 0)
    for i in range(2, 6):
        check(grid(i * 300), 0)
    assert len(cache._blocks) * cache._BLOCK_BYTES <= 1048576
    monkeypatch.setattr(config, "SENTINEL_STATE_CACHE_MIB", 0)
    check(grid(), 0)
    assert not cache._blocks
