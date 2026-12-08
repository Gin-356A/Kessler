import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from benchmarks import benchmark_step2_ab as bench
from app.models.satellite import DataFreshness, DataSourceStatus, SatelliteCategory, SatelliteRecord
from app.services import satellite_service


def _make_omm_sat(
    norad_id: int,
    category: SatelliteCategory,
    name: str,
    *,
    inclination: float,
    raan: float,
    mean_anomaly: float,
    mean_motion: float = 15.5,
) -> SatelliteRecord:
    return SatelliteRecord(
        object_name=name,
        norad_cat_id=norad_id,
        object_id=f"2026-{norad_id:03d}A",
        category=category,
        epoch="2026-11-28T06:00:00.000000",
        inclination=inclination,
        eccentricity=0.0001,
        ra_of_asc_node=raan,
        arg_of_pericenter=0.0,
        mean_anomaly=mean_anomaly,
        mean_motion=mean_motion,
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
            "MEAN_MOTION": mean_motion,
            "ECCENTRICITY": 0.0001,
            "INCLINATION": inclination,
            "RA_OF_ASC_NODE": raan,
            "ARG_OF_PERICENTER": 0.0,
            "MEAN_ANOMALY": mean_anomaly,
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


def _create_synthetic_catalog_db(db_path: Path) -> None:
    retrieved = datetime(2026, 11, 28, 6, 0, 0, tzinfo=timezone.utc)
    # Two objects with identical ascending node & phase at epoch -> guaranteed conjunction near t=0
    iss = _make_omm_sat(90001, SatelliteCategory.ISS, "SYNTH-ISS", inclination=51.6, raan=10.0, mean_anomaly=0.0)
    starlink = _make_omm_sat(90002, SatelliteCategory.STARLINK, "SYNTH-SL", inclination=97.0, raan=10.0, mean_anomaly=0.0)
    debris_a = _make_omm_sat(90003, SatelliteCategory.DEBRIS, "SYNTH-DEB-1", inclination=74.0, raan=120.0, mean_anomaly=45.0)
    debris_b = _make_omm_sat(90004, SatelliteCategory.DEBRIS, "SYNTH-DEB-2", inclination=82.0, raan=240.0, mean_anomaly=180.0)

    with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(db_path)):
        for cat, recs in (
            (SatelliteCategory.ISS, [iss]),
            (SatelliteCategory.STARLINK, [starlink]),
            (SatelliteCategory.DEBRIS, [debris_a, debris_b]),
        ):
            entry = satellite_service._CacheEntry()
            entry.records = recs
            entry.last_retrieved_at = retrieved
            entry.freshness = DataFreshness.FRESH
            entry.data_origin = DataSourceStatus.PERSISTED
            err = satellite_service._save_category_success_to_db(cat, entry)
            assert err is None, f"Failed to persist synthetic {cat}: {err}"


def _base_worker_payload(algorithm: str, events=None) -> dict:
    actual = "pair_batch" if algorithm == "reference" else "ckdtree"
    evs = list(events or [])
    return {
        "requested_algorithm": algorithm,
        "dataset_id": "ds-synth-1",
        "selected_objects": 4,
        "eligible_pairs": 6,
        "completeness": "complete",
        "is_truncated": False,
        "is_count_incomplete": False,
        "total_events_detected": len(evs),
        "returned_events": len(evs),
        "wall_ms": 100.0 if algorithm == "reference" else 70.0,
        "diagnostics": {
            "requested_algorithm": algorithm,
            "actual_algorithm_used": actual,
            "cache_hit": False,
            "interrupted": False,
            "failed": False,
        },
        "memory": {
            "peak_working_set_mb": 120.0 if algorithm == "reference" else 110.0,
            "peak_committed_mb": 150.0 if algorithm == "reference" else 140.0,
        },
        "events": evs,
    }


def _sample_event(event_id: str, pair, tca: str, sep: float, vel: float, score: float = 45.0, cls: str = "moderate"):
    return {
        "event_id": event_id,
        "pair": list(pair),
        "tca_utc": tca,
        "minimum_separation_km": sep,
        "relative_speed_km_s": vel,
        "risk": {"risk_score": score, "risk_classification": cls},
    }


def test_benchmark_end_to_end_subprocess_with_synthetic_conjunction(tmp_path):
    synth_db = tmp_path / "synth_catalog.db"
    _create_synthetic_catalog_db(synth_db)

    bench_script = Path(__file__).resolve().parent.parent / "benchmarks" / "benchmark_step2_ab.py"
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    before_tmp = {p.name for p in Path(tempfile.gettempdir()).glob("kessler_ab_*")}

    proc = subprocess.run(
        [
            sys.executable,
            str(bench_script),
            "--src-db",
            str(synth_db),
            "--screening-mode",
            "all_pairs",
            "--start-time",
            "2026-11-28T06:00:00Z",
            "--horizon-hours",
            "0.25",
            "--step-seconds",
            "30",
            "--threshold-km",
            "15.0",
            "--limit",
            "100",
        ],
        cwd=str(tmp_path),  # Intentionally outside backend/ without PYTHONPATH
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    json_start = proc.stdout.index("{")
    parsed = json.loads(proc.stdout[json_start:])
    summary = parsed["summary"]
    assert summary["CORRECTNESS"] == "PASS"
    assert summary["ref_actual_algorithm"] == "pair_batch"
    assert summary["opt_actual_algorithm"] == "ckdtree"
    assert summary["ref_cache_hit"] is False
    assert summary["opt_cache_hit"] is False
    assert summary["ref_events"] >= 1
    assert summary["opt_events"] == summary["ref_events"]
    assert summary["missing_encounters"] == 0
    assert summary["additional_encounters"] == 0
    assert summary["risk_presence_mismatches"] == 0
    assert summary["risk_classification_mismatches"] == 0
    assert summary["empty_result_agreement"] is False
    crit = parsed.get("critical_conjunctions")
    assert crit is not None
    assert crit["from_partial_screening"] is False
    assert len(crit["top_5_highest_risk"]) >= 1
    assert crit["minimum_separation_event"] is not None
    assert crit["top_5_highest_risk"][0]["pair_type"] == "active_vs_active"
    assert crit["top_5_highest_risk"][0]["involves_failed_propagation_object"] is False

    after_tmp = {p.name for p in Path(tempfile.gettempdir()).glob("kessler_ab_*")}
    assert after_tmp == before_tmp


def test_compare_results_matching_and_edge_cases():
    ev1 = _sample_event("e1", [90001, 90002], "2026-11-28T06:05:00+00:00", 1.2, 7.5, 62.5, "high")
    ev2 = _sample_event("e2", [90001, 90002], "2026-11-28T06:50:00+00:00", 3.4, 7.6, 30.0, "moderate")

    # Different ordering + multiple encounters for same pair -> PASS
    s_order = bench._compare_results(
        _base_worker_payload("reference", [ev1, ev2]),
        _base_worker_payload("ckdtree", [ev2, ev1]),
    )
    assert s_order["CORRECTNESS"] == "PASS"
    assert s_order["RUNTIME_PERFORMANCE"] == "IMPROVED"
    assert s_order["MEMORY_COMPARISON"] == "LOWER_PEAK_WS"

    # Missing event -> FAIL
    s_missing = bench._compare_results(
        _base_worker_payload("reference", [ev1, ev2]),
        _base_worker_payload("ckdtree", [ev1]),
    )
    assert s_missing["CORRECTNESS"] == "FAIL"
    assert s_missing["missing_encounters"] == 1

    # Additional event -> FAIL
    s_add = bench._compare_results(
        _base_worker_payload("reference", [ev1]),
        _base_worker_payload("ckdtree", [ev1, ev2]),
    )
    assert s_add["CORRECTNESS"] == "FAIL"
    assert s_add["additional_encounters"] == 1

    # Duplicate event -> FAIL
    s_dup = bench._compare_results(
        _base_worker_payload("reference", [ev1]),
        _base_worker_payload("ckdtree", [ev1, dict(ev1)]),
    )
    assert s_dup["CORRECTNESS"] == "FAIL"
    assert s_dup["duplicate_events_opt"] == 1

    # Numerical difference outside tolerance -> FAIL
    ev1_bad_sep = _sample_event("e1", [90001, 90002], "2026-11-28T06:05:00+00:00", 1.201, 7.5, 62.5, "high")
    s_diff = bench._compare_results(
        _base_worker_payload("reference", [ev1]),
        _base_worker_payload("ckdtree", [ev1_bad_sep]),
    )
    assert s_diff["CORRECTNESS"] == "FAIL"

    # Empty results -> PASS with explicit note
    s_empty = bench._compare_results(
        _base_worker_payload("reference", []),
        _base_worker_payload("ckdtree", []),
    )
    assert s_empty["CORRECTNESS"] == "PASS"
    assert s_empty["empty_result_agreement"] is True
    assert "not exercised" in s_empty["comparison_note"]

    # Equal event counts with different encounter identities -> FAIL
    ev3 = _sample_event("e3", [90003, 90004], "2026-11-28T06:05:00+00:00", 1.2, 7.5, 62.5, "high")
    s_equal_diff = bench._compare_results(
        _base_worker_payload("reference", [ev1]),
        _base_worker_payload("ckdtree", [ev3]),
    )
    assert s_equal_diff["CORRECTNESS"] == "FAIL"
    assert s_equal_diff["missing_encounters"] == 1
    assert s_equal_diff["additional_encounters"] == 1

    # Legitimate reference_aabb for >25000 pairs and <=1500 objects -> PASS
    ref_aabb = _base_worker_payload("reference", [ev1, ev2])
    ref_aabb["selected_objects"] = 592
    ref_aabb["eligible_pairs"] = 174936
    ref_aabb["diagnostics"]["actual_algorithm_used"] = "reference_aabb"
    ref_aabb["diagnostics"]["algorithm_mode"] = "reference_aabb"
    opt_large = _base_worker_payload("ckdtree", [ev1, ev2])
    opt_large["selected_objects"] = 592
    opt_large["eligible_pairs"] = 174936
    opt_large["diagnostics"]["algorithm_mode"] = "ckdtree"
    assert bench._compare_results(ref_aabb, opt_large)["CORRECTNESS"] == "PASS"

    # Legitimate pair_batch for >25000 pairs and >1500 objects with expected fallback_reason -> PASS
    ref_gt1500 = _base_worker_payload("reference", [ev1])
    ref_gt1500["selected_objects"] = 1600
    ref_gt1500["eligible_pairs"] = 1279200
    ref_gt1500["diagnostics"]["actual_algorithm_used"] = "pair_batch"
    ref_gt1500["diagnostics"]["fallback_reason"] = "num_objects_gt_1500_for_reference_aabb"
    opt_gt1500 = _base_worker_payload("ckdtree", [ev1])
    opt_gt1500["selected_objects"] = 1600
    opt_gt1500["eligible_pairs"] = 1279200
    assert bench._compare_results(ref_gt1500, opt_gt1500)["CORRECTNESS"] == "PASS"

    # Complete result whose event count equals requested limit (is_truncated=False) -> PASS
    assert s_order["ref_events"] == 2
    assert s_order["CORRECTNESS"] == "PASS"


def test_compare_results_inconclusive_conditions():
    ev1 = _sample_event("e1", [90001, 90002], "2026-11-28T06:05:00+00:00", 1.2, 7.5)

    # Incomplete screening
    opt_partial = _base_worker_payload("ckdtree", [ev1])
    opt_partial["completeness"] = "partial"
    assert bench._compare_results(_base_worker_payload("reference", [ev1]), opt_partial)["CORRECTNESS"] == "INCONCLUSIVE"

    # Truncated results
    opt_trunc = _base_worker_payload("ckdtree", [ev1])
    opt_trunc["is_truncated"] = True
    assert bench._compare_results(_base_worker_payload("reference", [ev1]), opt_trunc)["CORRECTNESS"] == "INCONCLUSIVE"

    # Unexpected algorithm fallback
    opt_fallback = _base_worker_payload("ckdtree", [ev1])
    opt_fallback["diagnostics"]["actual_algorithm_used"] = "pair_batch"
    s_fb = bench._compare_results(_base_worker_payload("reference", [ev1]), opt_fallback)
    assert s_fb["CORRECTNESS"] == "INCONCLUSIVE"
    assert s_fb["PERFORMANCE"] == "INCONCLUSIVE"

    # Cache hit
    opt_cached = _base_worker_payload("ckdtree", [ev1])
    opt_cached["diagnostics"]["cache_hit"] = True
    assert bench._compare_results(_base_worker_payload("reference", [ev1]), opt_cached)["CORRECTNESS"] == "INCONCLUSIVE"

    # Unexpected reference algorithm (e.g. pair_batch when reference_aabb expected)
    ref_wrong_alg = _base_worker_payload("reference", [ev1])
    ref_wrong_alg["selected_objects"] = 592
    ref_wrong_alg["eligible_pairs"] = 174936
    ref_wrong_alg["diagnostics"]["actual_algorithm_used"] = "pair_batch"
    opt_592 = _base_worker_payload("ckdtree", [ev1])
    opt_592["selected_objects"] = 592
    opt_592["eligible_pairs"] = 174936
    assert bench._compare_results(ref_wrong_alg, opt_592)["CORRECTNESS"] == "INCONCLUSIVE"

    # Unintended fallback on ckdtree
    opt_unintended_fb = _base_worker_payload("ckdtree", [ev1])
    opt_unintended_fb["diagnostics"]["fallback_reason"] = "unexpected"
    assert bench._compare_results(_base_worker_payload("reference", [ev1]), opt_unintended_fb)["CORRECTNESS"] == "INCONCLUSIVE"

    # Missing diagnostics
    ref_no_diag = _base_worker_payload("reference", [ev1])
    ref_no_diag["diagnostics"] = {}
    assert bench._compare_results(ref_no_diag, _base_worker_payload("ckdtree", [ev1]))["CORRECTNESS"] == "INCONCLUSIVE"

    # Inconsistent algorithm identifiers (algorithm_mode != actual_algorithm_used)
    opt_inconsistent = _base_worker_payload("ckdtree", [ev1])
    opt_inconsistent["diagnostics"]["algorithm_mode"] = "reference_aabb"
    assert bench._compare_results(_base_worker_payload("reference", [ev1]), opt_inconsistent)["CORRECTNESS"] == "INCONCLUSIVE"


def test_json_serialization_validation_and_worker_failures(tmp_path):
    # NumPy scalar serialization works; NaN raises ValueError
    sanitized = bench._sanitize_json_value({"x": np.float64(1.5), "n": np.int64(3)})
    assert sanitized == {"x": 1.5, "n": 3}
    with pytest.raises(ValueError, match="Non-finite"):
        bench._sanitize_json_value({"x": float("nan")})

    # Missing keys rejected
    with pytest.raises(ValueError, match="missing required keys"):
        bench._validate_worker_payload({"requested_algorithm": "ckdtree"}, "ckdtree")

    # Worker non-zero exit
    bad_cmd = [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(2)"]
    with pytest.raises(RuntimeError, match="failed with exit code 2"):
        bench._run_worker_subprocess(bad_cmd, tmp_path, "ckdtree", tmp_path / "missing.json")

    # Worker exits 0 without writing output JSON
    noop_cmd = [sys.executable, "-c", "pass"]
    with pytest.raises(FileNotFoundError, match="did not produce result file"):
        bench._run_worker_subprocess(noop_cmd, tmp_path, "ckdtree", tmp_path / "missing.json")

    # Worker writes malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json_cmd = [sys.executable, "-c", f"from pathlib import Path; Path({str(bad_json)!r}).write_text('{{bad')"]
    with pytest.raises(ValueError, match="malformed JSON"):
        bench._run_worker_subprocess(bad_json_cmd, tmp_path, "ckdtree", bad_json)


def test_preflight_memory_and_auto_start_time(tmp_path):
    synth_db = tmp_path / "synth_auto.db"
    _create_synthetic_catalog_db(synth_db)
    resolved = bench._resolve_snapshot_start_time(synth_db)
    assert resolved == "2026-11-28T06:00:00Z"

    with patch.object(bench, "_get_win_available_ram_mb", return_value=400.0):
        with pytest.raises(MemoryError, match="Low available physical RAM"):
            bench._preflight_memory_check(2000, 72.0, allow_low_memory=False)
        info = bench._preflight_memory_check(2000, 72.0, allow_low_memory=True)
        assert info["available_phys_mb"] == 400.0
        assert info["estimated_worker_peak_mb"] > 400.0
