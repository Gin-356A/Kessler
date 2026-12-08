import argparse
import ctypes
import ctypes.wintypes as wt
import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


class _WinMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_win_peak_memory_mb() -> Dict[str, Optional[float]]:
    if sys.platform != "win32":
        return {"peak_working_set_mb": None, "peak_committed_mb": None}
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_WinMemoryCounters), wt.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wt.BOOL
        pmc = _WinMemoryCounters()
        pmc.cb = ctypes.sizeof(_WinMemoryCounters)
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return {"peak_working_set_mb": None, "peak_committed_mb": None}
        return {
            "peak_working_set_mb": round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 2),
            "peak_committed_mb": round(float(pmc.PeakPagefileUsage) / (1024.0 * 1024.0), 2),
        }
    except Exception:
        return {"peak_working_set_mb": None, "peak_committed_mb": None}


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD),
        ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _get_win_available_ram_mb() -> Optional[float]:
    if sys.platform != "win32":
        return None
    try:
        ms = _WinMemoryStatusEx()
        ms.dwLength = ctypes.sizeof(_WinMemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return round(float(ms.ullAvailPhys) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return None


def _preflight_memory_check(
    effective_objects: int,
    horizon_hours: float,
    allow_low_memory: bool = False,
) -> Dict[str, Any]:
    pairs = (effective_objects * max(0, effective_objects - 1)) // 2
    # Conservative total worker working-set estimate (Python+Skyfield ~250 MB + pair/broadphase + propagation)
    est_worker_mb = round(
        250.0 + effective_objects * 0.25 + (pairs * 40.0) / (1024.0 * 1024.0) + (horizon_hours / 72.0) * 300.0,
        1,
    )
    avail_mb = _get_win_available_ram_mb()
    info = {
        "available_phys_mb": avail_mb,
        "estimated_worker_peak_mb": est_worker_mb,
    }
    if avail_mb is not None and effective_objects >= 1000 and avail_mb < est_worker_mb:
        msg = (
            f"Low available physical RAM ({avail_mb:.1f} MB) for {effective_objects} objects / "
            f"{horizon_hours}h (estimated worker peak ~{est_worker_mb:.1f} MB). "
            f"Close memory-heavy apps or pass --allow-low-memory to override."
        )
        if not allow_low_memory:
            raise MemoryError(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
    return info


def _resolve_snapshot_start_time(db_path: Path) -> str:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = conn.execute("SELECT MAX(last_retrieved_at) FROM category_state").fetchone()
        if row and row[0]:
            dt = datetime.fromisoformat(str(row[0]).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        row2 = conn.execute("SELECT MAX(retrieved_at) FROM satellite_records WHERE skyfield_valid = 1").fetchone()
        if row2 and row2[0]:
            dt = datetime.fromisoformat(str(row2[0]).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    finally:
        conn.close()
    raise RuntimeError(f"Could not determine retrieval timestamp from {db_path}")


def _sanitize_json_value(value: Any, path: str = "root") -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        if type(value).__name__ == "bool_":
            return bool(value)
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return value
    if isinstance(value, Enum):
        return _sanitize_json_value(value.value, path)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v, f"{path}[{i}]") for i, v in enumerate(value)]
    # Handle NumPy scalars / arrays without requiring numpy import at module top
    type_mod = type(value).__module__
    if type_mod == "numpy":
        if hasattr(value, "tolist"):
            return _sanitize_json_value(value.tolist(), path)
        if hasattr(value, "item"):
            return _sanitize_json_value(value.item(), path)
    raise TypeError(f"Unsupported type for JSON serialization at {path}: {type(value).__name__}")


def _create_isolated_db_snapshot(src_db: Path, dst_db: Path) -> int:
    if not src_db.exists():
        raise FileNotFoundError(f"Source database not found: {src_db}")
    src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    try:
        chk = src_conn.execute("PRAGMA integrity_check").fetchall()
        if chk != [("ok",)]:
            raise RuntimeError(f"Source database integrity_check failed: {chk}")
        dst_conn = sqlite3.connect(str(dst_db))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
        cnt_row = src_conn.execute("SELECT COUNT(*) FROM satellite_records WHERE skyfield_valid = 1").fetchone()
        return int(cnt_row[0]) if cnt_row else 0
    finally:
        src_conn.close()


def _run_worker(args: argparse.Namespace) -> int:
    if not args.db_path or not args.out_json:
        raise ValueError("Worker requires both --db-path and --out-json")

    os.environ["KESSLER_OFFLINE_MODE"] = "1"
    os.environ["KESSLER_CACHE_DB_PATH"] = str(args.db_path)
    os.environ["KESSLER_DEMO_REFERENCE_TIME"] = args.start_time
    os.environ["KESSLER_BROADPHASE_MODE"] = args.algorithm
    if args.limit > 1000:
        os.environ["COLLISION_MAX_LIMIT"] = str(args.limit)
    if getattr(args, "catalog_max_objects", 0) > 0:
        os.environ["CATALOG_MAX_OBJECTS"] = str(args.catalog_max_objects)
        os.environ["CATALOG_SELECTION_STRATEGY"] = "deterministic_nested"
        os.environ.setdefault("STARLINK_SAMPLE_SIZE", str(min(500, max(10, args.catalog_max_objects // 4))))
    if getattr(args, "scale_limits", False):
        os.environ["COLLISION_MAX_OBJECTS"] = str(max(2000, args.catalog_max_objects))
        os.environ["COLLISION_MAX_PAIRS"] = "2000000"
        os.environ["COLLISION_MAX_COARSE_PAIR_INTERVALS"] = "4500000000"
        os.environ["COLLISION_SCREENING_TIMEOUT_SECONDS"] = "300.0"
        os.environ["COLLISION_MAX_CANDIDATE_INTERVALS"] = "1000000"
        os.environ["COLLISION_MAX_REFINEMENT_EVALS_PER_SCREENING"] = "2000000"
        os.environ["COLLISION_MAX_STORED_EVENTS"] = "30000"
        os.environ["COLLISION_MAX_TEMP_MEMORY_MB"] = "512.0"

    from app.models.collision import ScreeningMode
    from app.services import collision_service, risk_service, satellite_service

    satellite_service.load_persisted_cache()
    collision_service.clear_collision_cache()
    t0_utc = datetime.fromisoformat(args.start_time.replace("Z", "+00:00")).astimezone(timezone.utc)

    all_recs, _, _ = satellite_service.get_all_satellites()
    cat_dist: Dict[str, int] = {"iss": 0, "starlink": 0, "debris": 0}
    ages_days: List[float] = []
    for r in all_recs:
        cat_dist[r.category.value] = cat_dist.get(r.category.value, 0) + 1
        if r.epoch:
            try:
                ep = datetime.fromisoformat(r.epoch.replace("Z", "+00:00"))
                if ep.tzinfo is None:
                    ep = ep.replace(tzinfo=timezone.utc)
                ages_days.append((t0_utc - ep).total_seconds() / 86400.0)
            except ValueError:
                pass
    ages_days.sort()
    orbital_age_stats = (
        {
            "min_age_days": round(ages_days[0], 4),
            "median_age_days": round(ages_days[len(ages_days) // 2], 4),
            "max_age_days": round(ages_days[-1], 4),
        }
        if ages_days
        else None
    )

    t_wall0 = time.perf_counter()
    res = collision_service.screen_collisions(
        mode=ScreeningMode(args.screening_mode),
        start_time=t0_utc,
        horizon_hours=args.horizon_hours,
        step_seconds=args.step_seconds,
        threshold_km=args.threshold_km,
        limit=args.limit,
    )
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    diag = collision_service.get_last_screening_diagnostics(scope="global") or {}
    mem = _get_win_peak_memory_mb()

    sat_by_norad = {int(r.norad_cat_id): r for r in all_recs}
    all_recs_dummy = None
    _ = all_recs_dummy

    risks: Dict[str, Dict[str, Any]] = {}
    assessments_by_id: Dict[str, Any] = {}
    risk_ms = 0.0
    risk_class_dist: Dict[str, int] = {}
    highest_risk_score: Optional[float] = None
    if res.events:
        t_r0 = time.perf_counter()
        batch_risk = risk_service.assess_conjunctions_batch(
            res.events,
            summary=res.summary,
            reference_time=t0_utc,
        )
        risk_ms = (time.perf_counter() - t_r0) * 1000.0
        for a in batch_risk.assessments:
            cls_val = a.risk_classification.value
            risk_class_dist[cls_val] = risk_class_dist.get(cls_val, 0) + 1
            score_val = float(a.risk_score)
            if highest_risk_score is None or score_val > highest_risk_score:
                highest_risk_score = score_val
            risks[a.event_id] = {
                "risk_score": score_val,
                "risk_classification": cls_val,
            }
            assessments_by_id[a.event_id] = a

    failed_norads = {
        int(item["norad_cat_id"])
        for item in (diag.get("affected_objects_summary") or ())
        if isinstance(item, dict) and "norad_cat_id" in item
    }
    is_partial_screening = res.summary.completeness.value != "complete"

    def _pair_type(cat_a: str, cat_b: str) -> str:
        a_deb = cat_a == "debris"
        b_deb = cat_b == "debris"
        if a_deb and b_deb:
            return "debris_vs_debris"
        if (not a_deb) and (not b_deb):
            return "active_vs_active"
        return "active_vs_debris"

    def _serialize_critical_encounter(ev: Any) -> Dict[str, Any]:
        ra = assessments_by_id.get(ev.event_id)
        sat_a = sat_by_norad.get(int(ev.object_a.norad_cat_id))
        sat_b = sat_by_norad.get(int(ev.object_b.norad_cat_id))
        return {
            "event_id": ev.event_id,
            "pair_type": _pair_type(ev.object_a.category.value, ev.object_b.category.value),
            "involves_failed_propagation_object": (
                int(ev.object_a.norad_cat_id) in failed_norads
                or int(ev.object_b.norad_cat_id) in failed_norads
            ),
            "from_partial_screening": is_partial_screening,
            "tca_utc": ev.tca_utc.isoformat(),
            "time_until_tca_seconds": float(ev.time_until_tca_seconds),
            "minimum_separation_km": float(ev.minimum_separation_km),
            "minimum_separation_m": round(float(ev.minimum_separation_km) * 1000.0, 3),
            "relative_speed_km_s": float(ev.relative_speed_km_s),
            "risk_score": float(ra.risk_score) if ra is not None else None,
            "risk_classification": ra.risk_classification.value if ra is not None else None,
            "data_confidence": (
                {
                    "confidence_level": ra.data_confidence.confidence_level.value,
                    "worst_freshness": ra.data_confidence.worst_freshness.value,
                    "refinement_status": ra.data_confidence.refinement_status,
                    "uncertainty_factors": list(ra.data_confidence.uncertainty_factors),
                    "confidence_note": ra.data_confidence.confidence_note,
                }
                if ra is not None
                else None
            ),
            "object_a": {
                "object_name": ev.object_a.object_name,
                "norad_cat_id": int(ev.object_a.norad_cat_id),
                "category": ev.object_a.category.value,
                "source_category": sat_a.source_category if sat_a is not None else None,
                "orbital_epoch_utc": ev.object_a.orbital_epoch_utc,
                "orbital_element_age_at_tca_seconds": ev.object_a.orbital_element_age_at_tca_seconds,
                "orbital_element_age_days": (
                    round(float(ev.object_a.orbital_element_age_at_tca_seconds) / 86400.0, 4)
                    if ev.object_a.orbital_element_age_at_tca_seconds is not None
                    else None
                ),
                "freshness": ev.object_a.freshness.value,
                "data_source_status": ev.object_a.data_source_status,
            },
            "object_b": {
                "object_name": ev.object_b.object_name,
                "norad_cat_id": int(ev.object_b.norad_cat_id),
                "category": ev.object_b.category.value,
                "source_category": sat_b.source_category if sat_b is not None else None,
                "orbital_epoch_utc": ev.object_b.orbital_epoch_utc,
                "orbital_element_age_at_tca_seconds": ev.object_b.orbital_element_age_at_tca_seconds,
                "orbital_element_age_days": (
                    round(float(ev.object_b.orbital_element_age_at_tca_seconds) / 86400.0, 4)
                    if ev.object_b.orbital_element_age_at_tca_seconds is not None
                    else None
                ),
                "freshness": ev.object_b.freshness.value,
                "data_source_status": ev.object_b.data_source_status,
            },
            "warnings": list(ev.warnings) + (list(ra.warnings) if ra is not None else []),
        }

    top_5_risk: List[Dict[str, Any]] = []
    min_sep_event: Optional[Dict[str, Any]] = None
    highest_risk_is_min_sep = False
    if res.events:
        sorted_by_risk = sorted(
            res.events,
            key=lambda e: (
                -(float(assessments_by_id[e.event_id].risk_score) if e.event_id in assessments_by_id else -1.0),
                float(e.minimum_separation_km),
                e.tca_utc,
                e.event_id,
            ),
        )
        top_5_risk = [_serialize_critical_encounter(e) for e in sorted_by_risk[:5]]
        min_ev = min(
            res.events,
            key=lambda e: (
                float(e.minimum_separation_km),
                -(float(assessments_by_id[e.event_id].risk_score) if e.event_id in assessments_by_id else -1.0),
                e.tca_utc,
                e.event_id,
            ),
        )
        min_sep_event = _serialize_critical_encounter(min_ev)
        highest_risk_is_min_sep = sorted_by_risk[0].event_id == min_ev.event_id

    min_sep = min((float(e.minimum_separation_km) for e in res.events), default=None)

    payload = {
        "requested_algorithm": args.algorithm,
        "dataset_id": res.summary.dataset_id,
        "selected_objects": res.summary.selected_objects,
        "eligible_pairs": res.summary.eligible_pairs,
        "category_distribution": cat_dist,
        "orbital_age_stats": orbital_age_stats,
        "failed_objects": res.summary.failed_objects,
        "failed_propagation_samples": res.summary.failed_propagation_samples,
        "screening_summary_details": {
            "fully_screened_pairs": res.summary.fully_screened_pairs,
            "partially_screened_pairs": res.summary.partially_screened_pairs,
            "unprocessed_pairs": res.summary.unprocessed_pairs,
            "skipped_pairs": res.summary.skipped_pairs,
            "candidate_intervals": res.summary.candidate_intervals,
            "subdivided_intervals": res.summary.subdivided_intervals,
            "unresolved_intervals": res.summary.unresolved_intervals,
            "unexamined_intervals": res.summary.unexamined_intervals,
            "refinement_failures": res.summary.refinement_failures,
        },
        "completeness": res.summary.completeness.value,
        "is_truncated": res.summary.is_truncated,
        "is_count_incomplete": res.summary.is_count_incomplete,
        "total_events_detected": res.summary.total_events_detected,
        "returned_events": res.summary.returned_events,
        "min_detected_separation_km": min_sep,
        "highest_risk_score": highest_risk_score,
        "risk_classification_distribution": risk_class_dist,
        "critical_conjunctions": {
            "from_partial_screening": is_partial_screening,
            "highest_risk_is_min_separation": highest_risk_is_min_sep,
            "top_5_highest_risk": top_5_risk,
            "minimum_separation_event": min_sep_event,
        },
        "risk_assessment_ms": round(risk_ms, 3),
        "warnings": list(res.summary.warnings),
        "wall_ms": round(wall_ms, 3),
        "diagnostics": diag,
        "memory": mem,
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "cpu_count": os.cpu_count(),
        },
        "events": [
            {
                "event_id": e.event_id,
                "pair": sorted([int(e.object_a.norad_cat_id), int(e.object_b.norad_cat_id)]),
                "tca_utc": e.tca_utc.isoformat(),
                "minimum_separation_km": float(e.minimum_separation_km),
                "relative_speed_km_s": float(e.relative_speed_km_s),
                "risk": risks.get(e.event_id),
            }
            for e in res.events
        ],
    }
    sanitized = _sanitize_json_value(payload)
    Path(args.out_json).write_text(json.dumps(sanitized, indent=2, allow_nan=False), encoding="utf-8")
    return 0


_REQUIRED_WORKER_KEYS = {
    "requested_algorithm",
    "dataset_id",
    "selected_objects",
    "eligible_pairs",
    "completeness",
    "is_truncated",
    "is_count_incomplete",
    "total_events_detected",
    "returned_events",
    "wall_ms",
    "diagnostics",
    "memory",
    "events",
}


def _validate_worker_payload(data: Any, expected_algorithm: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"Worker output for '{expected_algorithm}' must be a JSON object")
    missing_keys = sorted(_REQUIRED_WORKER_KEYS - set(data.keys()))
    if missing_keys:
        raise ValueError(f"Worker output for '{expected_algorithm}' missing required keys: {missing_keys}")
    if data["requested_algorithm"] != expected_algorithm:
        raise ValueError(
            f"Worker requested_algorithm mismatch: expected {expected_algorithm!r}, got {data['requested_algorithm']!r}"
        )
    if not isinstance(data["diagnostics"], dict):
        raise ValueError(f"Worker '{expected_algorithm}' diagnostics must be an object")
    if not isinstance(data["memory"], dict):
        raise ValueError(f"Worker '{expected_algorithm}' memory must be an object")
    if not isinstance(data["events"], list):
        raise ValueError(f"Worker '{expected_algorithm}' events must be a list")
    if not isinstance(data["wall_ms"], (int, float)) or not math.isfinite(float(data["wall_ms"])):
        raise ValueError(f"Worker '{expected_algorithm}' wall_ms must be finite")
    for idx, ev in enumerate(data["events"]):
        if not isinstance(ev, dict):
            raise ValueError(f"Worker '{expected_algorithm}' event[{idx}] must be an object")
        for key in ("pair", "tca_utc", "minimum_separation_km", "relative_speed_km_s"):
            if key not in ev:
                raise ValueError(f"Worker '{expected_algorithm}' event[{idx}] missing key {key!r}")
        if not isinstance(ev["pair"], list) or len(ev["pair"]) != 2:
            raise ValueError(f"Worker '{expected_algorithm}' event[{idx}].pair must be a 2-element list")
        for num_key in ("minimum_separation_km", "relative_speed_km_s"):
            val = ev[num_key]
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Worker '{expected_algorithm}' event[{idx}].{num_key} must be finite")
        datetime.fromisoformat(str(ev["tca_utc"]))
        if ev.get("risk") is not None:
            rk = ev["risk"]
            if not isinstance(rk, dict) or "risk_score" not in rk or "risk_classification" not in rk:
                raise ValueError(f"Worker '{expected_algorithm}' event[{idx}].risk is malformed")
            if not isinstance(rk["risk_score"], (int, float)) or not math.isfinite(float(rk["risk_score"])):
                raise ValueError(f"Worker '{expected_algorithm}' event[{idx}].risk.risk_score must be finite")
    return data


def _count_duplicate_events(events: List[Dict[str, Any]]) -> int:
    seen_ids = set()
    seen_sigs = set()
    dups = 0
    for ev in events:
        eid = ev.get("event_id")
        sig = (tuple(sorted(ev["pair"])), str(ev["tca_utc"]))
        is_dup = False
        if eid is not None:
            if eid in seen_ids:
                is_dup = True
            seen_ids.add(eid)
        if sig in seen_sigs:
            is_dup = True
        seen_sigs.add(sig)
        if is_dup:
            dups += 1
    return dups


def _expected_reference_algorithm(eligible_pairs: int, selected_objects: int) -> Tuple[str, Optional[str]]:
    if eligible_pairs > 25000 and selected_objects <= 1500:
        return "reference_aabb", None
    if eligible_pairs > 25000 and selected_objects > 1500:
        return "pair_batch", "num_objects_gt_1500_for_reference_aabb"
    return "pair_batch", None


def _compare_results(ref: Dict[str, Any], opt: Dict[str, Any]) -> Dict[str, Any]:
    inconclusive_reasons: List[str] = []
    if ref["dataset_id"] != opt["dataset_id"]:
        inconclusive_reasons.append("dataset_id_mismatch")
    if ref["eligible_pairs"] != opt["eligible_pairs"]:
        inconclusive_reasons.append("eligible_pairs_mismatch")
    if ref["completeness"] != "complete":
        inconclusive_reasons.append(f"ref_completeness_{ref['completeness']}")
    if opt["completeness"] != "complete":
        inconclusive_reasons.append(f"opt_completeness_{opt['completeness']}")
    if ref["is_truncated"] or opt["is_truncated"]:
        inconclusive_reasons.append("truncated_results")
    if ref["is_count_incomplete"] or opt["is_count_incomplete"]:
        inconclusive_reasons.append("incomplete_event_count")

    ref_diag = ref.get("diagnostics") or {}
    opt_diag = opt.get("diagnostics") or {}
    if not ref_diag:
        inconclusive_reasons.append("ref_missing_diagnostics")
    if not opt_diag:
        inconclusive_reasons.append("opt_missing_diagnostics")

    if ref_diag.get("cache_hit") is True or opt_diag.get("cache_hit") is True:
        inconclusive_reasons.append("cache_hit_detected")
    if ref_diag.get("interrupted") or opt_diag.get("interrupted"):
        inconclusive_reasons.append("interrupted_screening")
    if ref_diag.get("failed") or opt_diag.get("failed"):
        inconclusive_reasons.append("failed_screening")

    if ref_diag and ref_diag.get("requested_algorithm") != "reference":
        inconclusive_reasons.append(f"ref_requested_algorithm_{ref_diag.get('requested_algorithm')}")
    if opt_diag and opt_diag.get("requested_algorithm") != "ckdtree":
        inconclusive_reasons.append(f"opt_requested_algorithm_{opt_diag.get('requested_algorithm')}")

    ref_alg = ref_diag.get("actual_algorithm_used")
    opt_alg = opt_diag.get("actual_algorithm_used")
    if ref_diag and ref_diag.get("algorithm_mode") is not None and ref_diag.get("algorithm_mode") != ref_alg:
        inconclusive_reasons.append("ref_inconsistent_algorithm_identifiers")
    if opt_diag and opt_diag.get("algorithm_mode") is not None and opt_diag.get("algorithm_mode") != opt_alg:
        inconclusive_reasons.append("opt_inconsistent_algorithm_identifiers")

    exp_ref_alg, exp_ref_fallback = _expected_reference_algorithm(
        int(ref["eligible_pairs"]), int(ref["selected_objects"])
    )
    if ref_alg != exp_ref_alg:
        inconclusive_reasons.append(f"ref_actual_algorithm_{ref_alg}_expected_{exp_ref_alg}")
    elif ref_diag.get("fallback_reason") != exp_ref_fallback:
        inconclusive_reasons.append(f"ref_unexpected_fallback_{ref_diag.get('fallback_reason')}")

    if opt_alg != "ckdtree":
        inconclusive_reasons.append(f"opt_actual_algorithm_{opt_alg}")
    elif opt_diag.get("fallback_reason") is not None:
        inconclusive_reasons.append(f"opt_unexpected_fallback_{opt_diag.get('fallback_reason')}")

    correctness = "INCONCLUSIVE" if inconclusive_reasons else "PASS"

    ref_events: List[Dict[str, Any]] = ref["events"]
    opt_events: List[Dict[str, Any]] = opt["events"]
    dup_ref = _count_duplicate_events(ref_events)
    dup_opt = _count_duplicate_events(opt_events)

    used_opt = set()
    missing: List[Dict[str, Any]] = []
    max_sep_diff = 0.0
    max_tca_diff = 0.0
    max_vel_diff = 0.0
    max_risk_diff = 0.0
    risk_class_mismatches = 0
    risk_presence_mismatches = 0

    for re_item in ref_events:
        r_pair = tuple(sorted(re_item["pair"]))
        r_tca = datetime.fromisoformat(re_item["tca_utc"])
        best_idx = None
        best_dt = 999999.0
        for j, oe_item in enumerate(opt_events):
            if j in used_opt or tuple(sorted(oe_item["pair"])) != r_pair:
                continue
            dt = abs((datetime.fromisoformat(oe_item["tca_utc"]) - r_tca).total_seconds())
            if dt <= 1.0 and dt < best_dt:
                best_dt = dt
                best_idx = j
        if best_idx is None:
            missing.append(re_item)
            continue
        used_opt.add(best_idx)
        oe_item = opt_events[best_idx]
        max_sep_diff = max(max_sep_diff, abs(re_item["minimum_separation_km"] - oe_item["minimum_separation_km"]))
        max_tca_diff = max(max_tca_diff, best_dt)
        max_vel_diff = max(max_vel_diff, abs(re_item["relative_speed_km_s"] - oe_item["relative_speed_km_s"]))
        r_risk = re_item.get("risk")
        o_risk = oe_item.get("risk")
        if (r_risk is None) != (o_risk is None):
            risk_presence_mismatches += 1
        elif r_risk is not None and o_risk is not None:
            max_risk_diff = max(max_risk_diff, abs(r_risk["risk_score"] - o_risk["risk_score"]))
            if r_risk["risk_classification"] != o_risk["risk_classification"]:
                risk_class_mismatches += 1

    additional = [oe for j, oe in enumerate(opt_events) if j not in used_opt]
    if correctness == "PASS":
        if (
            missing
            or additional
            or dup_ref > 0
            or dup_opt > 0
            or risk_presence_mismatches > 0
            or risk_class_mismatches > 0
            or max_sep_diff > 1e-5
            or max_tca_diff > 0.02
            or max_vel_diff > 1e-5
            or max_risk_diff > 1e-3
        ):
            correctness = "FAIL"

    empty_result_agreement = len(ref_events) == 0 and len(opt_events) == 0 and correctness == "PASS"
    comparison_note = (
        "Zero conjunctions detected in both runs; encounter-level metric equivalence was not exercised."
        if empty_result_agreement
        else None
    )

    ref_ms = float(ref["wall_ms"])
    opt_ms = float(opt["wall_ms"])
    runtime_change_pct = round(((opt_ms - ref_ms) / ref_ms) * 100.0, 2) if ref_ms > 0 else None
    if correctness != "PASS":
        perf = "INCONCLUSIVE"
        runtime_perf = "INCONCLUSIVE"
    elif opt_ms < ref_ms * 0.95:
        perf = "IMPROVED"
        runtime_perf = "IMPROVED"
    elif opt_ms > ref_ms * 1.05:
        perf = "REGRESSED"
        runtime_perf = "REGRESSED"
    else:
        perf = "INCONCLUSIVE"
        runtime_perf = "UNCHANGED_WITHIN_5PCT"

    ref_ws = ref["memory"].get("peak_working_set_mb")
    opt_ws = opt["memory"].get("peak_working_set_mb")
    mem_change_pct = round(((opt_ws - ref_ws) / ref_ws) * 100.0, 2) if (ref_ws and opt_ws is not None and ref_ws > 0) else None
    if correctness != "PASS":
        mem_comp = "INCONCLUSIVE"
    elif ref_ws is None or opt_ws is None or ref_ws <= 0:
        mem_comp = "UNAVAILABLE"
    elif opt_ws < ref_ws * 0.95:
        mem_comp = "LOWER_PEAK_WS"
    elif opt_ws > ref_ws * 1.05:
        mem_comp = "HIGHER_PEAK_WS"
    else:
        mem_comp = "UNCHANGED_WITHIN_5PCT"

    return {
        "dataset_id_ref": ref["dataset_id"],
        "dataset_id_opt": opt["dataset_id"],
        "selected_objects": ref["selected_objects"],
        "eligible_pairs": ref["eligible_pairs"],
        "category_distribution": ref.get("category_distribution"),
        "orbital_age_stats": ref.get("orbital_age_stats"),
        "min_detected_separation_km": ref.get("min_detected_separation_km"),
        "highest_risk_score": ref.get("highest_risk_score"),
        "risk_classification_distribution": ref.get("risk_classification_distribution"),
        "ref_risk_assessment_ms": ref.get("risk_assessment_ms"),
        "opt_risk_assessment_ms": opt.get("risk_assessment_ms"),
        "environment": ref.get("environment"),
        "ref_actual_algorithm": ref["diagnostics"].get("actual_algorithm_used"),
        "opt_actual_algorithm": opt["diagnostics"].get("actual_algorithm_used"),
        "ref_cache_hit": ref["diagnostics"].get("cache_hit"),
        "opt_cache_hit": opt["diagnostics"].get("cache_hit"),
        "ref_events": len(ref_events),
        "opt_events": len(opt_events),
        "duplicate_events_ref": dup_ref,
        "duplicate_events_opt": dup_opt,
        "missing_encounters": len(missing),
        "additional_encounters": len(additional),
        "risk_presence_mismatches": risk_presence_mismatches,
        "risk_classification_mismatches": risk_class_mismatches,
        "max_sep_diff_km": round(max_sep_diff, 8),
        "max_tca_diff_s": round(max_tca_diff, 6),
        "max_vel_diff_km_s": round(max_vel_diff, 8),
        "max_risk_diff": round(max_risk_diff, 6),
        "empty_result_agreement": empty_result_agreement,
        "comparison_note": comparison_note,
        "inconclusive_reasons": inconclusive_reasons,
        "ref_wall_ms": ref_ms,
        "opt_wall_ms": opt_ms,
        "runtime_change_pct": runtime_change_pct,
        "ref_peak_ws_mb": ref_ws,
        "opt_peak_ws_mb": opt_ws,
        "ref_peak_committed_mb": ref["memory"].get("peak_committed_mb"),
        "opt_peak_committed_mb": opt["memory"].get("peak_committed_mb"),
        "memory_change_pct": mem_change_pct,
        "RUNTIME_PERFORMANCE": runtime_perf,
        "MEMORY_COMPARISON": mem_comp,
        "CORRECTNESS": correctness,
        "PERFORMANCE": perf,
    }


def _run_worker_subprocess(
    cmd: List[str],
    backend_dir: Path,
    alg: str,
    out_file: Path,
    timeout_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{backend_dir}{os.pathsep}{existing_pp}" if existing_pp else str(backend_dir)

    proc = subprocess.Popen(
        cmd,
        cwd=str(backend_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        proc.communicate()
        raise RuntimeError(f"Worker '{alg}' timed out after {timeout_seconds}s") from exc
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
        raise

    if proc.returncode != 0:
        err_tail = (stderr or stdout or "").strip()[-1500:]
        raise RuntimeError(f"Worker '{alg}' failed with exit code {proc.returncode}: {err_tail}")
    if not out_file.exists():
        raise FileNotFoundError(f"Worker '{alg}' exited 0 but did not produce result file: {out_file}")
    try:
        raw = json.loads(out_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Worker '{alg}' produced malformed JSON in {out_file}: {exc}") from exc
    return _validate_worker_payload(raw, alg)


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated fresh-process A/B collision screening benchmark")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--algorithm", choices=("reference", "ckdtree"), default="ckdtree")
    parser.add_argument("--db-path", default="")
    parser.add_argument("--out-json", default="")
    parser.add_argument("--src-db", default="data/kessler_cache_backup.db")
    parser.add_argument("--screening-mode", default="all_pairs")
    parser.add_argument("--start-time", default="2026-11-28T06:30:00Z")
    parser.add_argument("--horizon-hours", type=float, default=72.0)
    parser.add_argument("--step-seconds", type=int, default=120)
    parser.add_argument("--threshold-km", type=float, default=15.0)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--catalog-max-objects", type=int, default=0)
    parser.add_argument("--scale-limits", action="store_true")
    parser.add_argument("--allow-low-memory", action="store_true")
    parser.add_argument("--worker-timeout", type=float, default=None)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()

    if args.worker:
        return _run_worker(args)

    src_db_arg = Path(args.src_db)
    src_db = src_db_arg.resolve() if src_db_arg.is_absolute() else (BACKEND_DIR / src_db_arg).resolve()
    try:
        with tempfile.TemporaryDirectory(prefix="kessler_ab_") as tmpdir:
            iso_db = Path(tmpdir) / "isolated_catalog.db"
            valid_cnt = _create_isolated_db_snapshot(src_db, iso_db)
            effective_objs = min(valid_cnt, args.catalog_max_objects) if args.catalog_max_objects > 0 else valid_cnt
            preflight = _preflight_memory_check(
                effective_objs,
                args.horizon_hours,
                allow_low_memory=args.allow_low_memory,
            )
            start_time_str = (
                _resolve_snapshot_start_time(iso_db)
                if args.start_time.strip().lower() == "auto"
                else args.start_time
            )
            print(
                f"Isolated DB created: valid_objects={valid_cnt}, effective_objects={effective_objs}, "
                f"start_time={start_time_str}, avail_ram_mb={preflight['available_phys_mb']}, "
                f"est_worker_peak_mb={preflight['estimated_worker_peak_mb']}, src={src_db}"
            )

            order = ("ckdtree", "reference") if args.reverse else ("reference", "ckdtree")
            results: Dict[str, Dict[str, Any]] = {}
            for alg in order:
                out_file = Path(tmpdir) / f"{alg}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--algorithm",
                    alg,
                    "--db-path",
                    str(iso_db),
                    "--out-json",
                    str(out_file),
                    "--screening-mode",
                    args.screening_mode,
                    "--start-time",
                    start_time_str,
                    "--horizon-hours",
                    str(args.horizon_hours),
                    "--step-seconds",
                    str(args.step_seconds),
                    "--threshold-km",
                    str(args.threshold_km),
                    "--limit",
                    str(args.limit),
                    "--catalog-max-objects",
                    str(args.catalog_max_objects),
                ]
                if args.scale_limits:
                    cmd.append("--scale-limits")
                results[alg] = _run_worker_subprocess(
                    cmd,
                    BACKEND_DIR,
                    alg,
                    out_file,
                    timeout_seconds=args.worker_timeout,
                )

            summary = _compare_results(results["reference"], results["ckdtree"])
            print(
                json.dumps(
                    {
                        "summary": summary,
                        "reference_diag": results["reference"]["diagnostics"],
                        "ckdtree_diag": results["ckdtree"]["diagnostics"],
                        "reference_summary_details": results["reference"].get("screening_summary_details"),
                        "ckdtree_summary_details": results["ckdtree"].get("screening_summary_details"),
                        "ckdtree_warnings": results["ckdtree"].get("warnings"),
                        "critical_conjunctions": results["ckdtree"].get("critical_conjunctions"),
                    },
                    indent=2,
                    allow_nan=False,
                )
            )
            return 0 if summary["CORRECTNESS"] == "PASS" else 1
    except KeyboardInterrupt:
        print("Benchmark interrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Benchmark execution failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
