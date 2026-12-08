from datetime import datetime, timedelta, timezone
import threading
from typing import Dict, List, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import pytest

from app.models.collision import ScreeningCompleteness, ScreeningMode
from app.models.satellite import DataFreshness, DataSourceStatus, SatelliteCategory, SatelliteRecord
from app.services import collision_service, risk_service
from app.services.orbit_service import InvalidParametersError


def _make_sat(norad_id: int, category: SatelliteCategory, name: str) -> SatelliteRecord:
    return SatelliteRecord(
        object_name=name,
        norad_cat_id=norad_id,
        object_id=f"2026-{norad_id:03d}A",
        category=category,
        epoch="2026-11-28T06:00:00Z",
        inclination=51.6,
        eccentricity=0.001,
        ra_of_asc_node=10.0,
        arg_of_pericenter=20.0,
        mean_anomaly=30.0,
        mean_motion=15.5,
        bstar=0.0001,
        retrieved_at=datetime(2026, 11, 28, 6, 0, 0, tzinfo=timezone.utc),
        source_provider="celestrak",
        source_category="synthetic",
        freshness=DataFreshness.FRESH,
        skyfield_valid=True,
        raw_omm={
            "OBJECT_NAME": name,
            "OBJECT_ID": f"2026-{norad_id:03d}A",
            "EPOCH": "2026-11-28T06:00:00.000000",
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


def _exhaustive_reference_min_sep(
    idx_a: int,
    idx_b: int,
    evaluator,
    start_utc: datetime,
    horizon_seconds: float,
    sample_dt: float = 0.5,
) -> float:
    offsets = np.arange(0.0, horizon_seconds + 1e-9, sample_dt)
    times = [start_utc + timedelta(seconds=float(s)) for s in offsets]
    pa, _, ma = evaluator(idx_a, times)
    pb, _, mb = evaluator(idx_b, times)
    valid = ma & mb & np.isfinite(pa).all(axis=1) & np.isfinite(pb).all(axis=1)
    if not valid.any():
        return float("inf")
    dists = np.linalg.norm(pa[valid] - pb[valid], axis=1)
    return float(np.min(dists))


def _circular_or_linear_evaluator(trajs: Sequence[dict]):
    def _eval(obj_idx: int, times: Sequence[datetime]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        spec = trajs[obj_idx]
        n = len(times)
        pos = np.full((n, 3), np.nan, dtype=np.float64)
        vel = np.full((n, 3), np.nan, dtype=np.float64)
        mask = np.ones(n, dtype=bool)
        t0 = spec["t0"]
        for k, t in enumerate(times):
            dt = (t - t0).total_seconds()
            if spec.get("invalid_after") is not None and dt > spec["invalid_after"]:
                mask[k] = False
                continue
            if spec["kind"] == "linear_orbit":
                p = spec["p0"] + spec["v0"] * dt
                v = spec["v0"]
            elif spec["kind"] == "oscillating":
                omega = spec["omega"]
                amp = spec["amp"]
                p = spec["p0"] + np.array([amp * np.sin(omega * dt), spec["vy"] * dt, 0.0])
                v = np.array([amp * omega * np.cos(omega * dt), spec["vy"], 0.0])
            else:
                p = spec["p0"] + spec["v0"] * dt
                v = spec["v0"]
            pos[k] = p
            vel[k] = v
        return pos, vel, mask

    return _eval


def test_ckdtree_matches_reference_across_all_modes(monkeypatch):
    t0 = datetime(2026, 11, 28, 6, 30, 0, tzinfo=timezone.utc)
    sats = [
        _make_sat(1001, SatelliteCategory.ISS, "SAT-ISS"),
        _make_sat(1002, SatelliteCategory.STARLINK, "SAT-SL1"),
        _make_sat(1003, SatelliteCategory.STARLINK, "SAT-SL2"),
        _make_sat(2001, SatelliteCategory.DEBRIS, "DEB-1"),
        _make_sat(2002, SatelliteCategory.DEBRIS, "DEB-2"),
        _make_sat(2003, SatelliteCategory.DEBRIS, "DEB-3"),
    ]
    trajs = [
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([6800.0, -50.0, 0.0]), "v0": np.array([0.0, 7.5, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([6802.0, 50.0, 0.0]), "v0": np.array([0.0, -7.5, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([7100.0, 0.0, 0.0]), "v0": np.array([0.0, 7.2, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([6800.0, 220.0, 1.0]), "v0": np.array([0.0, -7.4, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([6801.0, 220.0, 1.0]), "v0": np.array([0.0, -7.4, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([9000.0, 0.0, 0.0]), "v0": np.array([0.0, 6.0, 0.0])},
    ]
    ev_fn = _circular_or_linear_evaluator(trajs)
    snapshot = (
        {
            SatelliteCategory.ISS: [sats[0]],
            SatelliteCategory.STARLINK: [sats[1], sats[2]],
            SatelliteCategory.DEBRIS: [sats[3], sats[4], sats[5]],
        },
        {c: [] for c in SatelliteCategory},
        {c: DataSourceStatus.PERSISTED for c in SatelliteCategory},
        True,
    )

    for mode in (
        ScreeningMode.ALL_PAIRS,
        ScreeningMode.SATELLITES_VS_DEBRIS,
        ScreeningMode.SATELLITES_VS_SATELLITES,
        ScreeningMode.SINGLE_VS_ALL,
    ):
        target_id = 1001 if mode == ScreeningMode.SINGLE_VS_ALL else None
        with patch.object(collision_service.satellite_service, "capture_dataset_snapshot", return_value=snapshot):
            monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "reference")
            collision_service.clear_collision_cache()
            ref_res = collision_service.screen_collisions(
                mode=mode,
                start_time=t0,
                horizon_hours=0.2,
                step_seconds=10,
                threshold_km=15.0,
                target_norad_id=target_id,
                evaluator=ev_fn,
            )

            monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "ckdtree")
            collision_service.clear_collision_cache()
            opt_res = collision_service.screen_collisions(
                mode=mode,
                start_time=t0,
                horizon_hours=0.2,
                step_seconds=10,
                threshold_km=15.0,
                target_norad_id=target_id,
                evaluator=ev_fn,
            )

        assert len(opt_res.events) == len(ref_res.events)
        assert opt_res.summary.completeness == ref_res.summary.completeness
        for eo, er in zip(opt_res.events, ref_res.events):
            assert (eo.object_a.norad_cat_id, eo.object_b.norad_cat_id) == (
                er.object_a.norad_cat_id,
                er.object_b.norad_cat_id,
            )
            assert abs(eo.minimum_separation_km - er.minimum_separation_km) <= 1e-6
            assert abs((eo.tca_utc - er.tca_utc).total_seconds()) <= 0.01
            assert abs(eo.relative_speed_km_s - er.relative_speed_km_s) <= 1e-6
            ro = risk_service.assess_conjunction(eo, screening_completeness=opt_res.summary.completeness)
            rr = risk_service.assess_conjunction(er, screening_completeness=ref_res.summary.completeness)
            assert abs(ro.risk_score - rr.risk_score) <= 1e-4


def test_independent_exhaustive_edge_cases_and_diagnostics(monkeypatch):
    t0 = datetime(2026, 11, 28, 6, 30, 0, tzinfo=timezone.utc)
    sats = [
        _make_sat(3001, SatelliteCategory.STARLINK, "BETWEEN-A"),
        _make_sat(3002, SatelliteCategory.DEBRIS, "BETWEEN-B"),
        _make_sat(3003, SatelliteCategory.STARLINK, "MULTI-A"),
        _make_sat(3004, SatelliteCategory.DEBRIS, "MULTI-B"),
        _make_sat(3005, SatelliteCategory.DEBRIS, "PARALLEL-A"),
        _make_sat(3006, SatelliteCategory.DEBRIS, "PARALLEL-B"),
        _make_sat(3007, SatelliteCategory.DEBRIS, "INVALID-OBJ"),
        _make_sat(3008, SatelliteCategory.DEBRIS, "EDGE-INSIDE"),
        _make_sat(3009, SatelliteCategory.DEBRIS, "EDGE-OUTSIDE"),
        _make_sat(3010, SatelliteCategory.DEBRIS, "WIDE-CLUSTER"),
    ]
    trajs = [
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([6800.0, -37.5, 0.0]), "v0": np.array([0.0, 7.5, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([6800.4, 37.5, 0.0]), "v0": np.array([0.0, -7.5, 0.0])},
        {"kind": "oscillating", "t0": t0, "p0": np.array([7200.0, 0.0, 0.0]), "amp": 12.0, "omega": 2.0 * np.pi / 180.0, "vy": 7.0},
        {"kind": "oscillating", "t0": t0, "p0": np.array([7200.0, 0.0, 0.0]), "amp": -12.0, "omega": 2.0 * np.pi / 180.0, "vy": 7.0},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([7500.0, 0.0, 0.0]), "v0": np.array([0.0, 7.1, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([7504.9, 0.0, 0.0]), "v0": np.array([0.0, 7.1001, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([6800.0, 0.0, 0.0]), "v0": np.array([0.0, 7.5, 0.0]), "invalid_after": 15.0},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([8000.0, 0.0, 0.0]), "v0": np.array([0.0, 7.0, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([8010.2, 0.0, 0.0]), "v0": np.array([0.0, 7.0, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([8000.0, 0.0, 0.0]), "v0": np.array([0.0, 7.0, 0.0])},
    ]
    ev_fn = _circular_or_linear_evaluator(trajs)
    snapshot = (
        {
            SatelliteCategory.ISS: [],
            SatelliteCategory.STARLINK: [sats[0], sats[2]],
            SatelliteCategory.DEBRIS: [sats[1], sats[3], sats[4], sats[5], sats[6], sats[7], sats[8], sats[9]],
        },
        {c: [] for c in SatelliteCategory},
        {c: DataSourceStatus.PERSISTED for c in SatelliteCategory},
        True,
    )

    monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "ckdtree")
    collision_service.clear_collision_cache()
    with patch.object(collision_service.satellite_service, "capture_dataset_snapshot", return_value=snapshot):
        res = collision_service.screen_collisions(
            mode=ScreeningMode.ALL_PAIRS,
            start_time=t0,
            horizon_hours=0.11,
            step_seconds=10,
            threshold_km=10.0,
            evaluator=ev_fn,
        )

    pairs_found: Dict[Tuple[int, int], List[float]] = {}
    for ev in res.events:
        a, b = ev.object_a.norad_cat_id, ev.object_b.norad_cat_id
        assert a < b
        pairs_found.setdefault((a, b), []).append(ev.minimum_separation_km)

    assert (3001, 3002) in pairs_found
    assert pairs_found[(3001, 3002)][0] <= 0.5
    assert (3003, 3004) in pairs_found
    assert len(pairs_found[(3003, 3004)]) >= 2
    assert (3005, 3006) in pairs_found
    assert (3008, 3010) in pairs_found
    assert (3008, 3009) not in pairs_found

    ex_sep = _exhaustive_reference_min_sep(0, 1, ev_fn, t0, 0.11 * 3600.0, sample_dt=0.25)
    assert abs(pairs_found[(3001, 3002)][0] - ex_sep) <= 0.05

    diag = collision_service.get_last_screening_diagnostics()
    assert diag is not None
    assert diag["requested_algorithm"] == "ckdtree"
    assert diag["actual_algorithm_used"] == "ckdtree"
    assert diag["cache_hit"] is False
    assert diag["unique_pairs"] == 45
    assert diag["distinct_events"] == res.summary.total_events_detected
    assert diag["invalid_states"] > 0

    resolved, comp = collision_service.resolve_trusted_conjunction_by_id(res.events[0].event_id)
    assert resolved.event_id == res.events[0].event_id
    assert comp in (ScreeningCompleteness.COMPLETE, ScreeningCompleteness.PARTIAL)


def test_analytical_wide_radius_cache_isolation_and_diagnostics(monkeypatch):
    t0 = datetime(2026, 11, 28, 6, 30, 0, tzinfo=timezone.utc)
    sats = [
        _make_sat(4001, SatelliteCategory.ISS, "EXACT-A"),
        _make_sat(4002, SatelliteCategory.STARLINK, "EXACT-B"),
        _make_sat(4003, SatelliteCategory.DEBRIS, "WIDE-A"),
        _make_sat(4004, SatelliteCategory.DEBRIS, "WIDE-B"),
        _make_sat(4005, SatelliteCategory.DEBRIS, "NAN-OBJ"),
    ]

    # Exact analytical encounter: A and B cross at t* = 37.5 s (between 30s and 40s coarse steps)
    # p_a(t) = [7000, 7.5*(t - 37.5), 0], p_b(t) = [7000.5, -7.5*(t - 37.5), 0]
    # Analytical d_min = 0.5 km at t* = 37.5 s, v_rel = 15.0 km/s.
    # WIDE-A and WIDE-B move at 900 km/s across +/-30000 km -> circumradius > 2500 km, crossing at t* = 37.5 s with d_min = 0.0 km.
    trajs = [
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([7000.0, -7.5 * 37.5, 0.0]), "v0": np.array([0.0, 7.5, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([7000.5, 7.5 * 37.5, 0.0]), "v0": np.array([0.0, -7.5, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([8500.0, -900.0 * 37.5, 0.0]), "v0": np.array([0.0, 900.0, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([8500.0, 900.0 * 37.5, 0.0]), "v0": np.array([0.0, -900.0, 0.0])},
        {"kind": "linear_orbit", "t0": t0, "p0": np.array([np.nan, np.nan, np.nan]), "v0": np.array([0.0, 0.0, 0.0])},
    ]
    ev_fn = _circular_or_linear_evaluator(trajs)
    snapshot = (
        {
            SatelliteCategory.ISS: [sats[0]],
            SatelliteCategory.STARLINK: [sats[1]],
            SatelliteCategory.DEBRIS: [sats[2], sats[3], sats[4]],
        },
        {c: [] for c in SatelliteCategory},
        {c: DataSourceStatus.PERSISTED for c in SatelliteCategory},
        True,
    )

    with patch.object(collision_service.satellite_service, "capture_dataset_snapshot", return_value=snapshot):
        monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "invalid_mode")
        with pytest.raises(InvalidParametersError):
            collision_service.screen_collisions(
                mode=ScreeningMode.ALL_PAIRS,
                start_time=t0,
                horizon_hours=0.05,
                step_seconds=10,
                threshold_km=5.0,
                evaluator=ev_fn,
            )

        monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "reference")
        collision_service.clear_collision_cache()
        r_ref = collision_service.screen_collisions(
            mode=ScreeningMode.ALL_PAIRS,
            start_time=t0,
            horizon_hours=0.05,
            step_seconds=10,
            threshold_km=5.0,
            evaluator=ev_fn,
        )
        d_ref = collision_service.get_last_screening_diagnostics(scope="thread")
        assert d_ref is not None
        assert d_ref["requested_algorithm"] == "reference"
        assert d_ref["actual_algorithm_used"] == "pair_batch"
        assert d_ref["cache_hit"] is False

        # Switching mode without clearing cache must NOT hit reference cache
        monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "ckdtree")
        r_ck = collision_service.screen_collisions(
            mode=ScreeningMode.ALL_PAIRS,
            start_time=t0,
            horizon_hours=0.05,
            step_seconds=10,
            threshold_km=5.0,
            evaluator=ev_fn,
        )
        d_ck = collision_service.get_last_screening_diagnostics(scope="thread")
        assert d_ck is not None
        assert d_ck["requested_algorithm"] == "ckdtree"
        assert d_ck["actual_algorithm_used"] == "ckdtree"
        assert d_ck["cache_hit"] is False
        assert r_ck.summary.served_from_cache is False

        # Cache isolation & cache-hit diagnostics (evaluator=None enables result cache)
        monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "reference")
        collision_service.clear_collision_cache()
        r_ref_nocache = collision_service.screen_collisions(
            mode=ScreeningMode.ALL_PAIRS,
            start_time=t0,
            horizon_hours=0.05,
            step_seconds=10,
            threshold_km=5.0,
        )
        assert r_ref_nocache.summary.served_from_cache is False

        # Switching mode without clearing cache must NOT hit reference cache
        monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "ckdtree")
        r_ck_nocache = collision_service.screen_collisions(
            mode=ScreeningMode.ALL_PAIRS,
            start_time=t0,
            horizon_hours=0.05,
            step_seconds=10,
            threshold_km=5.0,
        )
        assert r_ck_nocache.summary.served_from_cache is False
        d_ck_nocache = collision_service.get_last_screening_diagnostics(scope="thread")
        assert d_ck_nocache is not None
        assert d_ck_nocache["requested_algorithm"] == "ckdtree"
        assert d_ck_nocache["actual_algorithm_used"] == "ckdtree"
        assert d_ck_nocache["cache_hit"] is False

        # Second call in same mode hits cache and records cache_hit=True
        r_cached = collision_service.screen_collisions(
            mode=ScreeningMode.ALL_PAIRS,
            start_time=t0,
            horizon_hours=0.05,
            step_seconds=10,
            threshold_km=5.0,
        )
        assert r_cached.summary.served_from_cache is True
        d_hit = collision_service.get_last_screening_diagnostics(scope="thread")
        assert d_hit is not None
        assert d_hit["cache_hit"] is True
        assert d_hit["actual_algorithm_used"] == "cache_hit"

        # Auto mode on small pair count uses pair_batch and records reason
        monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "auto")
        collision_service.clear_collision_cache()
        collision_service.screen_collisions(
            mode=ScreeningMode.ALL_PAIRS,
            start_time=t0,
            horizon_hours=0.05,
            step_seconds=10,
            threshold_km=5.0,
            evaluator=ev_fn,
        )
        d_auto = collision_service.get_last_screening_diagnostics()
        assert d_auto is not None
        assert d_auto["actual_algorithm_used"] == "pair_batch"
        assert d_auto["fallback_reason"] == "num_pairs_le_25000_auto_pair_batch"

    by_pair = {(e.object_a.norad_cat_id, e.object_b.norad_cat_id): e for e in r_ck.events}
    assert len(r_ck.events) == len(r_ref.events)
    assert (4001, 4002) in by_pair
    assert (4003, 4004) in by_pair
    assert abs(by_pair[(4001, 4002)].minimum_separation_km - 0.5) <= 1e-3
    assert abs((by_pair[(4001, 4002)].tca_utc - (t0 + timedelta(seconds=37.5))).total_seconds()) <= 0.01
    assert abs(by_pair[(4001, 4002)].relative_speed_km_s - 15.0) <= 1e-4
    assert by_pair[(4003, 4004)].minimum_separation_km <= 5.0
    assert abs((by_pair[(4003, 4004)].tca_utc - (t0 + timedelta(seconds=37.5))).total_seconds()) <= 0.01

    # Interrupted screening records interrupted=True
    monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "ckdtree")
    cancel_ev = threading.Event()
    cancel_ev.set()
    sum_int, _, comp_int = collision_service._run_screening_core(
        ScreeningMode.ALL_PAIRS,
        t0,
        t0,
        "demonstration",
        0.05,
        10,
        5.0,
        None,
        None,
        sats,
        [(0, 1), (2, 3)],
        5,
        0,
        [],
        {c: DataSourceStatus.PERSISTED for c in SatelliteCategory},
        DataSourceStatus.PERSISTED,
        False,
        True,
        "ds_int",
        evaluator=ev_fn,
        cancel_event=cancel_ev,
    )
    assert not comp_int
    assert sum_int.completeness != ScreeningCompleteness.COMPLETE
    d_int = collision_service.get_last_screening_diagnostics()
    assert d_int is not None
    assert d_int["interrupted"] is True


def test_partial_decay_onset_and_bounded_affected_object_diagnostics(monkeypatch):
    t0 = datetime(2026, 12, 8, 18, 42, 59, tzinfo=timezone.utc)
    sats = [
        _make_sat(5001, SatelliteCategory.ISS, "VALID-ISS"),
        _make_sat(5002, SatelliteCategory.STARLINK, "DECAY-SL"),
        _make_sat(5003, SatelliteCategory.DEBRIS, "VALID-DEB"),
    ]

    def decay_eval(obj_idx: int, times: Sequence[datetime]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(times)
        pos = np.zeros((n, 3), dtype=np.float64)
        vel = np.zeros((n, 3), dtype=np.float64)
        mask = np.ones(n, dtype=bool)
        for k, ts in enumerate(times):
            dt = (ts - t0).total_seconds()
            if obj_idx == 1 and dt >= 60.0:
                pos[k] = np.nan
                vel[k] = np.nan
                mask[k] = False
            else:
                pos[k] = [7000.0 + obj_idx * 50.0, 7.5 * dt, 0.0]
                vel[k] = [0.0, 7.5, 0.0]
        return pos, vel, mask

    monkeypatch.setenv("KESSLER_BROADPHASE_MODE", "ckdtree")
    sum_p, _, comp_p = collision_service._run_screening_core(
        ScreeningMode.ALL_PAIRS,
        t0,
        t0,
        "demonstration",
        0.05,  # 180s -> 19 coarse samples (0..180s), invalid at 60..180s (13 samples)
        10,
        5.0,
        None,
        None,
        sats,
        [(0, 1), (0, 2), (1, 2)],
        3,
        0,
        [],
        {c: DataSourceStatus.PERSISTED for c in SatelliteCategory},
        DataSourceStatus.PERSISTED,
        False,
        True,
        "ds_decay",
        evaluator=decay_eval,
    )
    assert not comp_p
    assert sum_p.completeness == ScreeningCompleteness.PARTIAL
    assert sum_p.failed_objects == 0
    assert sum_p.failed_propagation_samples == 13
    diag = collision_service.get_last_screening_diagnostics()
    assert diag is not None
    assert diag["invalid_coarse_states"] == 13
    assert diag["unique_affected_objects"] == 1
    assert len(diag["affected_objects_summary"]) == 1
    assert diag["affected_objects_summary"][0]["norad_cat_id"] == 5002
    assert diag["affected_objects_summary"][0]["invalid_samples"] == 13
    assert diag["first_invalid_timestamp_utc"] == (t0 + timedelta(seconds=60)).isoformat()
    assert diag["last_invalid_timestamp_utc"] == (t0 + timedelta(seconds=180)).isoformat()
    assert "partial_pairs" in diag["completeness_reasons"]
    assert diag["refinement_eval_budget"] is not None
