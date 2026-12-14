"""
Collision Simulation Laboratory service (Step 7).

Provides isolated, deterministic Mode A (Predicted Close Approach) and Mode B
(Hypothetical Collision) scenario construction and synchronized trajectory
generation on top of existing SGP4 propagation and trusted screening evidence.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from skyfield.framelib import itrs

from app import config
from app.services import compute_engine
from app.models.collision import ConjunctionEvent, ScreeningCompleteness
from app.models.maneuver import DynamicsModelType, ManeuverDeltaVInput
from app.models.satellite import DataFreshness, SatelliteCategory, SatelliteRecord
from app.models.simulation import (
    EncounterLocalFrameBasis,
    HypotheticalCollisionAssumption,
    PhysicalVsDisplayMetadata,
    SecondaryScreeningStatus,
    SimulationArchivedDemoRequest,
    SimulationAvoidanceRequest,
    SimulationAvoidanceResponse,
    SimulationAvoidanceSample,
    SimulationCapabilitiesResponse,
    SimulationDeleteResponse,
    SimulationFrame,
    SimulationFromConjunctionRequest,
    SimulationMode,
    SimulationObjectMetadata,
    SimulationObjectRole,
    SimulationScenarioMetadata,
    SimulationScenarioStatus,
    SimulationSourceMetadata,
    SimulationSourceType,
    SimulationTrajectoryResponse,
    SimulationTrajectorySample,
    Step8PlaybackExtension,
    Step9ImpactExtension,
    Step10AvoidanceExtension,
)
from app.services import (
    collision_job_service,
    collision_service,
    maneuver_dynamics,
    orbit_service,
    risk_service,
    satellite_service,
)

logger = logging.getLogger("kessler.simulation_service")

_SCIENTIFIC_DISCLAIMER = (
    "Simulation trajectories are derived from SGP4 OMM propagation. Mode A preserves "
    "predicted orbital geometry; Mode B applies an explicit counterfactual kinematic "
    "displacement for illustrative collision analysis and is not a physical prediction "
    "or maneuver."
)


class SimulationNotFoundError(LookupError):
    pass


class SimulationExpiredError(LookupError):
    pass


class SimulationAccessDeniedError(PermissionError):
    pass


class SimulationValidationError(ValueError):
    pass


class SimulationOverloadError(RuntimeError):
    pass


class SimulationUnavailableError(RuntimeError):
    pass


@dataclass
class _StoredScenario:
    scenario_id: str
    session_id: Optional[str]
    created_monotonic: float
    expires_monotonic: float
    metadata: SimulationScenarioMetadata
    samples: List[SimulationTrajectorySample]
    window_start_utc: datetime
    window_end_utc: datetime
    tca_utc: datetime
    minimum_sampled_separation_km: Optional[float]
    minimum_sampled_separation_t_rel_s: Optional[float]
    valid_sample_count: int
    invalid_sample_count: int
    rec_a: SatelliteRecord
    rec_b: SatelliteRecord
    rot_local: np.ndarray
    origin_gcrs: np.ndarray
    avoidance: Optional[SimulationAvoidanceResponse] = None


_scenario_lock = threading.RLock()
_scenarios: "OrderedDict[str, _StoredScenario]" = OrderedDict()
_generation_semaphore = threading.BoundedSemaphore(config.SIMULATION_MAX_CONCURRENT_GENERATIONS)
_executor_lock = threading.Lock()
_executor: Optional[ThreadPoolExecutor] = None


def ensure_simulation_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=config.SIMULATION_MAX_CONCURRENT_GENERATIONS,
                thread_name_prefix="kessler-sim",
            )
        return _executor


def shutdown_simulation_service() -> None:
    global _executor
    with _scenario_lock:
        _scenarios.clear()
    with _executor_lock:
        if _executor is not None:
            _executor.shutdown(wait=False, cancel_futures=True)
            _executor = None


def clear_scenarios_for_testing() -> None:
    with _scenario_lock:
        _scenarios.clear()


def _prune_expired_locked(now_mono: Optional[float] = None) -> None:
    now = time.monotonic() if now_mono is None else now_mono
    expired_ids = [sid for sid, item in _scenarios.items() if now >= item.expires_monotonic]
    for sid in expired_ids:
        _scenarios.pop(sid, None)


def _validate_window_params(
    window_before_seconds: float,
    window_after_seconds: float,
    step_seconds: float,
) -> List[float]:
    if not (math.isfinite(window_before_seconds) and 1.0 <= window_before_seconds <= config.SIMULATION_MAX_HALF_WINDOW_SECONDS):
        raise SimulationValidationError(
            f"window_before_seconds must be in [1.0, {config.SIMULATION_MAX_HALF_WINDOW_SECONDS}]."
        )
    if not (math.isfinite(window_after_seconds) and 1.0 <= window_after_seconds <= config.SIMULATION_MAX_HALF_WINDOW_SECONDS):
        raise SimulationValidationError(
            f"window_after_seconds must be in [1.0, {config.SIMULATION_MAX_HALF_WINDOW_SECONDS}]."
        )
    if not (math.isfinite(step_seconds) and config.SIMULATION_MIN_STEP_SECONDS <= step_seconds <= config.SIMULATION_MAX_STEP_SECONDS):
        raise SimulationValidationError(
            f"step_seconds must be in [{config.SIMULATION_MIN_STEP_SECONDS}, {config.SIMULATION_MAX_STEP_SECONDS}]."
        )

    offsets: List[float] = [-float(window_before_seconds), 0.0, float(window_after_seconds)]

    t = -float(window_before_seconds)
    while t < 0.0:
        offsets.append(t)
        t += float(step_seconds)

    t = 0.0
    while t < float(window_after_seconds):
        offsets.append(t)
        t += float(step_seconds)

    offsets_sorted = sorted(offsets)
    deduped: List[float] = []
    for val in offsets_sorted:
        if not deduped or abs(val - deduped[-1]) > 1e-6:
            deduped.append(0.0 if abs(val) <= 1e-6 else round(val, 6))

    if len(deduped) > config.SIMULATION_MAX_SAMPLES_PER_SCENARIO:
        raise SimulationValidationError(
            f"Requested window/step produces {len(deduped)} samples, exceeding limit "
            f"{config.SIMULATION_MAX_SAMPLES_PER_SCENARIO}."
        )
    return deduped


def _symbolic_model_id(record: SatelliteRecord) -> str:
    if record.norad_cat_id == 25544 or "ISS" in record.object_name.upper():
        return "iss"
    if record.category == SatelliteCategory.STARLINK or "STARLINK" in record.object_name.upper():
        return "starlink"
    return "debris"


def _illustrative_mass_kg(record: SatelliteRecord) -> float:
    model_id = _symbolic_model_id(record)
    if model_id == "iss":
        return 420000.0
    if model_id == "starlink":
        return 260.0
    return 15.0


def _physical_radius_km(record: SatelliteRecord) -> float:
    model_id = _symbolic_model_id(record)
    if model_id == "iss":
        return 0.055
    if model_id == "starlink":
        return 0.006
    return 0.002


def _rotation_matrix_to_quaternion_xyzw(mat: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert a 3x3 proper orthogonal matrix into a unit quaternion (x, y, z, w)."""
    tr = float(mat[0, 0] + mat[1, 1] + mat[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = float((mat[2, 1] - mat[1, 2]) / s)
        qy = float((mat[0, 2] - mat[2, 0]) / s)
        qz = float((mat[1, 0] - mat[0, 1]) / s)
    elif mat[0, 0] > mat[1, 1] and mat[0, 0] > mat[2, 2]:
        s = math.sqrt(1.0 + float(mat[0, 0] - mat[1, 1] - mat[2, 2])) * 2.0
        qw = float((mat[2, 1] - mat[1, 2]) / s)
        qx = 0.25 * s
        qy = float((mat[0, 1] + mat[1, 0]) / s)
        qz = float((mat[0, 2] + mat[2, 0]) / s)
    elif mat[1, 1] > mat[2, 2]:
        s = math.sqrt(1.0 + float(mat[1, 1] - mat[0, 0] - mat[2, 2])) * 2.0
        qw = float((mat[0, 2] - mat[2, 0]) / s)
        qx = float((mat[0, 1] + mat[1, 0]) / s)
        qy = 0.25 * s
        qz = float((mat[1, 2] + mat[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + float(mat[2, 2] - mat[0, 0] - mat[1, 1])) * 2.0
        qw = float((mat[1, 0] - mat[0, 1]) / s)
        qx = float((mat[0, 2] + mat[2, 0]) / s)
        qy = float((mat[1, 2] + mat[2, 1]) / s)
        qz = 0.25 * s

    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 0.0 or not math.isfinite(norm):
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def _illustrative_orientation_quat(
    pos_km: np.ndarray,
    vel_km_s: np.ndarray,
) -> Optional[Tuple[float, float, float, float]]:
    if not (np.isfinite(pos_km).all() and np.isfinite(vel_km_s).all()):
        return None
    v_norm = float(np.linalg.norm(vel_km_s))
    r_norm = float(np.linalg.norm(pos_km))
    if v_norm < 1e-9 or r_norm < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    x_hat = vel_km_s / v_norm
    r_hat = pos_km / r_norm
    y_raw = np.cross(r_hat, x_hat)
    y_norm = float(np.linalg.norm(y_raw))
    if y_norm < 1e-9:
        cardinal = np.array([1.0, 0.0, 0.0]) if abs(x_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        y_raw = np.cross(cardinal, x_hat)
        y_norm = float(np.linalg.norm(y_raw))
    y_hat = y_raw / y_norm
    z_hat = np.cross(x_hat, y_hat)
    mat = np.column_stack([x_hat, y_hat, z_hat])
    return _rotation_matrix_to_quaternion_xyzw(mat)


def _build_encounter_local_basis(
    r_pri_tca: np.ndarray,
    v_pri_tca: np.ndarray,
    v_sec_tca: np.ndarray,
) -> Tuple[EncounterLocalFrameBasis, np.ndarray]:
    v_rel = v_sec_tca - v_pri_tca
    v_rel_norm = float(np.linalg.norm(v_rel))
    degenerate = False
    if v_rel_norm >= 1e-9 and np.isfinite(v_rel).all():
        x_axis = v_rel / v_rel_norm
    else:
        degenerate = True
        r_norm = float(np.linalg.norm(r_pri_tca))
        if r_norm >= 1e-9 and np.isfinite(r_pri_tca).all():
            x_axis = r_pri_tca / r_norm
        else:
            x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    y_raw = np.cross(r_pri_tca, x_axis)
    y_norm = float(np.linalg.norm(y_raw))
    if y_norm < 1e-9 or not np.isfinite(y_norm):
        degenerate = True
        cardinal = np.array([1.0, 0.0, 0.0]) if abs(x_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        y_raw = np.cross(cardinal, x_axis)
        y_norm = float(np.linalg.norm(y_raw))
    y_axis = y_raw / y_norm
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / float(np.linalg.norm(z_axis))

    rot_local = np.vstack([x_axis, y_axis, z_axis])
    basis = EncounterLocalFrameBasis(
        origin_description="Primary object GCRS position at TCA",
        origin_gcrs_km=(float(r_pri_tca[0]), float(r_pri_tca[1]), float(r_pri_tca[2])),
        origin_velocity_gcrs_km_s=(float(v_pri_tca[0]), float(v_pri_tca[1]), float(v_pri_tca[2])),
        x_axis_gcrs=(float(x_axis[0]), float(x_axis[1]), float(x_axis[2])),
        y_axis_gcrs=(float(y_axis[0]), float(y_axis[1]), float(y_axis[2])),
        z_axis_gcrs=(float(z_axis[0]), float(z_axis[1]), float(z_axis[2])),
        degenerate_fallback_used=degenerate,
        velocity_note=(
            "primary_vel_gcrs_km_s, secondary_vel_gcrs_km_s, and relative_speed_gcrs_km_s are "
            "inertial GCRS velocities (km/s); no Earth-fixed ITRF coordinate velocity derivatives "
            "are computed. ENCOUNTER_LOCAL positions are instantaneous offsets from the TCA origin "
            "projected onto the fixed TCA orthonormal encounter basis."
        ),
    )
    return basis, rot_local


def _raised_cosine_taper(
    t_rel_s: float,
    window_before_s: float,
    window_after_s: float,
) -> Tuple[float, float]:
    """
    Smooth C1 raised-cosine displacement taper w(t) in [0, 1] and its derivative dw/dt.
    w(0) = 1, dw/dt(0) = 0; w(-W_before) = 0, w(+W_after) = 0.
    """
    if t_rel_s < 0.0:
        half_w = window_before_s
        if t_rel_s <= -half_w:
            return 0.0, 0.0
        arg = math.pi * (-t_rel_s) / half_w
        w = 0.5 * (1.0 + math.cos(arg))
        dw_dt = 0.5 * (math.pi / half_w) * math.sin(arg)
        return w, dw_dt
    elif t_rel_s > 0.0:
        half_w = window_after_s
        if t_rel_s >= half_w:
            return 0.0, 0.0
        arg = math.pi * t_rel_s / half_w
        w = 0.5 * (1.0 + math.cos(arg))
        dw_dt = -0.5 * (math.pi / half_w) * math.sin(arg)
        return w, dw_dt
    return 1.0, 0.0


def _tuple3(vec: np.ndarray) -> Tuple[float, float, float]:
    return (float(vec[0]), float(vec[1]), float(vec[2]))


@compute_engine.coordinated("simulation", SimulationOverloadError)
def _construct_scenario_sync(
    *,
    session_id: Optional[str],
    mode: SimulationMode,
    source_type: SimulationSourceType,
    source_label: str,
    event: ConjunctionEvent,
    completeness: ScreeningCompleteness,
    eval_ref_time: datetime,
    rec_a: SatelliteRecord,
    rec_b: SatelliteRecord,
    dataset_id: Optional[str],
    job_id: Optional[str],
    window_before_seconds: float,
    window_after_seconds: float,
    step_seconds: float,
    risk_score: Optional[float],
    risk_classification: Optional[str],
    scientific_confidence: Optional[str],
) -> SimulationScenarioMetadata:
    offsets = _validate_window_params(window_before_seconds, window_after_seconds, step_seconds)
    tca_utc = orbit_service.normalize_utc_timestamp(event.tca_utc)
    timestamps = [tca_utc + timedelta(seconds=off) for off in offsets]
    tca_idx = next(i for i, off in enumerate(offsets) if off == 0.0)

    sat_a, err_a = orbit_service.get_or_build_earth_satellite(rec_a)
    if sat_a is None:
        raise SimulationUnavailableError(f"Primary object SGP4 initialization failed: {err_a}")
    sat_b, err_b = orbit_service.get_or_build_earth_satellite(rec_b)
    if sat_b is None:
        raise SimulationUnavailableError(f"Secondary object SGP4 initialization failed: {err_b}")

    ts = satellite_service.get_shared_timescale()
    t_vec = ts.from_datetimes(timestamps)

    geo_a = sat_a.at(t_vec)
    geo_b = sat_b.at(t_vec)
    pos_a_gcrs = np.asarray(geo_a.position.km, dtype=np.float64)
    vel_a_gcrs = np.asarray(geo_a.velocity.km_per_s, dtype=np.float64)
    pos_b_gcrs = np.asarray(geo_b.position.km, dtype=np.float64)
    vel_b_gcrs = np.asarray(geo_b.velocity.km_per_s, dtype=np.float64)

    rot_itrf_all = np.asarray(itrs.rotation_at(t_vec), dtype=np.float64)

    r_pri_tca = pos_a_gcrs[:, tca_idx]
    v_pri_tca = vel_a_gcrs[:, tca_idx]
    r_sec_tca = pos_b_gcrs[:, tca_idx]
    v_sec_tca = vel_b_gcrs[:, tca_idx]

    if not (
        np.isfinite(r_pri_tca).all()
        and np.isfinite(v_pri_tca).all()
        and np.isfinite(r_sec_tca).all()
        and np.isfinite(v_sec_tca).all()
    ):
        raise SimulationUnavailableError("SGP4 propagation produced non-finite state at TCA.")

    basis, rot_local = _build_encounter_local_basis(r_pri_tca, v_pri_tca, v_sec_tca)
    origin_gcrs = r_pri_tca

    hypothetical_assumption: Optional[HypotheticalCollisionAssumption] = None
    delta_r_tca = r_pri_tca - r_sec_tca
    delta_r_mag = float(np.linalg.norm(delta_r_tca))

    if mode == SimulationMode.HYPOTHETICAL_COLLISION:
        hypothetical_assumption = HypotheticalCollisionAssumption(
            modified_object_role=SimulationObjectRole.SECONDARY,
            modified_norad_cat_id=rec_b.norad_cat_id,
            applied_displacement_km=_tuple3(delta_r_tca),
            applied_displacement_magnitude_km=delta_r_mag,
            taper_function="raised_cosine_c1_window",
            original_miss_distance_km=float(event.minimum_separation_km),
            hypothetical_miss_distance_km=0.0,
            hypothetical_impact_time_utc=tca_utc,
            limitations=[
                "Counterfactual kinematic displacement applied strictly to secondary trajectory for visualization.",
                "Not a physical delta-v maneuver and not a prediction of actual impact.",
                "Genuine screening evidence, orbital elements, and risk score remain unchanged.",
            ],
        )

    samples: List[SimulationTrajectorySample] = []
    valid_count = 0
    invalid_count = 0
    min_sep: Optional[float] = None
    min_sep_t_rel: Optional[float] = None

    for idx, (dt_utc, t_rel) in enumerate(zip(timestamps, offsets)):
        ra = pos_a_gcrs[:, idx]
        va = vel_a_gcrs[:, idx]
        rb = pos_b_gcrs[:, idx].copy()
        vb = vel_b_gcrs[:, idx].copy()

        ok_a = bool(np.isfinite(ra).all() and np.isfinite(va).all() and np.linalg.norm(ra) > 0.0)
        ok_b = bool(np.isfinite(rb).all() and np.isfinite(vb).all() and np.linalg.norm(rb) > 0.0)
        if not (ok_a and ok_b):
            invalid_count += 1
            samples.append(
                SimulationTrajectorySample(
                    t_utc=dt_utc,
                    t_rel_tca_seconds=float(t_rel),
                    is_tca=(idx == tca_idx),
                    valid=False,
                    invalid_reason="Non-finite or zero-radius SGP4 state",
                )
            )
            continue

        if mode == SimulationMode.HYPOTHETICAL_COLLISION:
            w, dw_dt = _raised_cosine_taper(t_rel, window_before_seconds, window_after_seconds)
            rb = rb + w * delta_r_tca
            vb = vb + dw_dt * delta_r_tca

        ra_local = rot_local @ (ra - origin_gcrs)
        rb_local = rot_local @ (rb - origin_gcrs)

        rot_itrf = rot_itrf_all[:, :, idx]
        ra_itrf = rot_itrf @ ra
        rb_itrf = rot_itrf @ rb

        sep_km = float(np.linalg.norm(rb - ra))
        rel_speed = float(np.linalg.norm(vb - va))
        if not (math.isfinite(sep_km) and math.isfinite(rel_speed)):
            invalid_count += 1
            samples.append(
                SimulationTrajectorySample(
                    t_utc=dt_utc,
                    t_rel_tca_seconds=float(t_rel),
                    is_tca=(idx == tca_idx),
                    valid=False,
                    invalid_reason="Non-finite derived separation or relative speed",
                )
            )
            continue

        valid_count += 1
        if min_sep is None or sep_km < min_sep:
            min_sep = sep_km
            min_sep_t_rel = float(t_rel)

        samples.append(
            SimulationTrajectorySample(
                t_utc=dt_utc,
                t_rel_tca_seconds=float(t_rel),
                is_tca=(idx == tca_idx),
                primary_gcrs_km=_tuple3(ra),
                primary_vel_gcrs_km_s=_tuple3(va),
                secondary_gcrs_km=_tuple3(rb),
                secondary_vel_gcrs_km_s=_tuple3(vb),
                primary_local_km=_tuple3(ra_local),
                secondary_local_km=_tuple3(rb_local),
                primary_itrf_km=_tuple3(ra_itrf),
                secondary_itrf_km=_tuple3(rb_itrf),
                separation_km=sep_km,
                relative_speed_gcrs_km_s=rel_speed,
                primary_orientation_quat=_illustrative_orientation_quat(ra, va),
                secondary_orientation_quat=_illustrative_orientation_quat(rb, vb),
                valid=True,
                invalid_reason=None,
            )
        )

    age_a_sec, warn_a = orbit_service.compute_epoch_age_and_warning(rec_a, tca_utc)
    age_b_sec, warn_b = orbit_service.compute_epoch_age_and_warning(rec_b, tca_utc)
    age_a_days = round(age_a_sec / 86400.0, 4) if age_a_sec is not None else None
    age_b_days = round(age_b_sec / 86400.0, 4) if age_b_sec is not None else None

    warnings: List[str] = []
    if warn_a:
        warnings.append(warn_a)
    if warn_b:
        warnings.append(warn_b)
    if invalid_count > 0:
        warnings.append(f"{invalid_count} trajectory sample(s) marked invalid due to SGP4 propagation errors.")
    if completeness != ScreeningCompleteness.COMPLETE:
        warnings.append(f"Source screening completeness is '{completeness.value}'.")

    status = (
        SimulationScenarioStatus.READY
        if invalid_count == 0
        else SimulationScenarioStatus.PARTIAL
    )

    maneuverable_roles: List[SimulationObjectRole] = []
    if rec_a.category != SatelliteCategory.DEBRIS:
        maneuverable_roles.append(SimulationObjectRole.PRIMARY)
    if rec_b.category != SatelliteCategory.DEBRIS:
        maneuverable_roles.append(SimulationObjectRole.SECONDARY)

    now_utc = datetime.now(timezone.utc)
    now_mono = time.monotonic()
    scenario_id = f"sim_{uuid.uuid4().hex[:16]}"
    expires_utc = now_utc + timedelta(seconds=config.SIMULATION_SCENARIO_TTL_SECONDS)

    seed_material = f"{event.event_id}:{rec_a.norad_cat_id}:{rec_b.norad_cat_id}:{tca_utc.isoformat()}"
    deterministic_seed = abs(hash(seed_material)) % (2**31 - 1)

    metadata = SimulationScenarioMetadata(
        scenario_id=scenario_id,
        mode=mode,
        status=status,
        created_at_utc=now_utc,
        expires_at_utc=expires_utc,
        window_before_seconds=float(window_before_seconds),
        window_after_seconds=float(window_after_seconds),
        step_seconds=float(step_seconds),
        sample_count=len(samples),
        primary_object=SimulationObjectMetadata(
            norad_cat_id=rec_a.norad_cat_id,
            object_name=rec_a.object_name,
            category=rec_a.category.value,
            role=SimulationObjectRole.PRIMARY,
            epoch=rec_a.epoch,
            orbital_element_age_days=age_a_days,
            symbolic_model_id=_symbolic_model_id(rec_a),
        ),
        secondary_object=SimulationObjectMetadata(
            norad_cat_id=rec_b.norad_cat_id,
            object_name=rec_b.object_name,
            category=rec_b.category.value,
            role=SimulationObjectRole.SECONDARY,
            epoch=rec_b.epoch,
            orbital_element_age_days=age_b_days,
            symbolic_model_id=_symbolic_model_id(rec_b),
        ),
        source=SimulationSourceMetadata(
            source_type=source_type,
            source_label=source_label,
            event_id=event.event_id,
            dataset_id=dataset_id,
            job_id=job_id,
            evaluation_reference_time_utc=orbit_service.normalize_utc_timestamp(eval_ref_time),
            screening_completeness=completeness.value,
            orbital_element_ages_days={"primary": age_a_days, "secondary": age_b_days},
            original_tca_utc=tca_utc,
            original_miss_distance_km=float(event.minimum_separation_km),
            original_relative_velocity_km_s=float(event.relative_velocity_gcrs_km_s.speed_km_s),
            original_risk_score=risk_score,
            original_risk_classification=risk_classification,
            scientific_confidence=scientific_confidence,
        ),
        encounter_local_frame=basis,
        hypothetical_assumption=hypothetical_assumption,
        physical_vs_display=PhysicalVsDisplayMetadata(
            physical_radii_km={
                "primary": _physical_radius_km(rec_a),
                "secondary": _physical_radius_km(rec_b),
            },
            display_scale_note=(
                "3D spacecraft models and preview markers use symbolic display scaling "
                "for legibility; physical separation and miss distance use true orbital km."
            ),
            symbolic_model_ids={
                "primary": _symbolic_model_id(rec_a),
                "secondary": _symbolic_model_id(rec_b),
            },
            orientation_convention=(
                "Illustrative velocity-aligned body triad (not verified attitude telemetry)."
            ),
        ),
        step8_playback=Step8PlaybackExtension(
            tca_utc=tca_utc,
            window_start_utc=timestamps[0],
            window_end_utc=timestamps[-1],
            recommended_step_seconds=float(step_seconds),
            tca_offset_seconds=0.0,
        ),
        step9_impact=Step9ImpactExtension(
            impact_time_utc=tca_utc if mode == SimulationMode.HYPOTHETICAL_COLLISION else None,
            impact_location_gcrs_km=_tuple3(r_pri_tca) if mode == SimulationMode.HYPOTHETICAL_COLLISION else None,
            pre_impact_primary_velocity_gcrs_km_s=_tuple3(v_pri_tca) if mode == SimulationMode.HYPOTHETICAL_COLLISION else None,
            pre_impact_secondary_velocity_gcrs_km_s=_tuple3(v_sec_tca) if mode == SimulationMode.HYPOTHETICAL_COLLISION else None,
            illustrative_mass_kg={
                "primary": _illustrative_mass_kg(rec_a),
                "secondary": _illustrative_mass_kg(rec_b),
            },
            deterministic_seed=deterministic_seed,
        ),
        step10_avoidance=Step10AvoidanceExtension(
            maneuverable_roles=maneuverable_roles,
            recommended_maneuver_role=maneuverable_roles[0] if maneuverable_roles else None,
            avoidance_trajectory_slot_available=True,
        ),
        warnings=warnings,
        scientific_disclaimer=_SCIENTIFIC_DISCLAIMER,
    )

    stored = _StoredScenario(
        scenario_id=scenario_id,
        session_id=session_id,
        created_monotonic=now_mono,
        expires_monotonic=now_mono + config.SIMULATION_SCENARIO_TTL_SECONDS,
        metadata=metadata,
        samples=samples,
        window_start_utc=timestamps[0],
        window_end_utc=timestamps[-1],
        tca_utc=tca_utc,
        minimum_sampled_separation_km=min_sep,
        minimum_sampled_separation_t_rel_s=min_sep_t_rel,
        valid_sample_count=valid_count,
        invalid_sample_count=invalid_count,
        rec_a=rec_a,
        rec_b=rec_b,
        rot_local=rot_local.copy(),
        origin_gcrs=origin_gcrs.copy(),
    )

    with _scenario_lock:
        _prune_expired_locked(now_mono)
        while len(_scenarios) >= config.SIMULATION_MAX_SCENARIOS:
            _scenarios.popitem(last=False)
        _scenarios[scenario_id] = stored
        _scenarios.move_to_end(scenario_id)

    return metadata


def _load_archived_demo_payload() -> dict:
    path = Path(config.SIMULATION_ARCHIVED_DEMO_PATH)
    if not path.is_file():
        raise SimulationUnavailableError(f"Archived demo fixture not found at {path}.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SimulationUnavailableError(f"Failed to load archived demo fixture: {exc}") from exc


def create_scenario_from_conjunction(
    req: SimulationFromConjunctionRequest,
    session_id: Optional[str] = None,
) -> SimulationScenarioMetadata:
    _validate_window_params(req.window_before_seconds, req.window_after_seconds, req.step_seconds)
    acquired = _generation_semaphore.acquire(timeout=2.0)
    if not acquired:
        raise SimulationOverloadError("Simulation generator is busy; please retry shortly.")
    try:
        if req.job_id:
            try:
                collision_job_service.get_job_manager().get_result(req.job_id, session_id=session_id)
            except Exception as exc:
                logger.debug("Optional job rehydration skipped for job_id=%s: %s", req.job_id, exc)

        try:
            event, completeness = collision_service.resolve_trusted_conjunction_by_id(
                req.event_id,
                dataset_id=req.dataset_id,
            )
            evidence, lease_id = collision_service.acquire_trusted_conjunction_evidence(event)
        except LookupError as exc:
            raise SimulationNotFoundError(str(exc)) from exc
        except ValueError as exc:
            raise SimulationValidationError(str(exc)) from exc

        try:
            rec_a, rec_b = evidence.materialize_records()
            eval_ref_time = getattr(evidence, "evaluation_reference_time_utc", None) or event.tca_utc
            ds_id = req.dataset_id or getattr(evidence, "dataset_id", None)
        finally:
            collision_service.release_trusted_evidence_lease(lease_id)

        risk = risk_service.assess_conjunction(
            event,
            screening_completeness=completeness,
            reference_time=eval_ref_time,
        )
        risk_cls = risk.risk_classification.value if risk.risk_classification is not None else None
        conf = risk.data_confidence.confidence_level.value if risk.data_confidence is not None else None

        return _construct_scenario_sync(
            session_id=session_id,
            mode=req.mode,
            source_type=SimulationSourceType.TRUSTED_CONJUNCTION,
            source_label=("Archived screening replay" if config.KESSLER_DEMO_REFERENCE_TIME
                          else "Trusted screening evidence"),
            event=event,
            completeness=completeness,
            eval_ref_time=eval_ref_time,
            rec_a=rec_a,
            rec_b=rec_b,
            dataset_id=ds_id,
            job_id=req.job_id,
            window_before_seconds=req.window_before_seconds,
            window_after_seconds=req.window_after_seconds,
            step_seconds=req.step_seconds,
            risk_score=risk.risk_score,
            risk_classification=str(risk_cls) if risk_cls is not None else None,
            scientific_confidence=str(conf) if conf is not None else None,
        )
    finally:
        _generation_semaphore.release()


def create_archived_demo_scenario(
    req: SimulationArchivedDemoRequest,
    session_id: Optional[str] = None,
) -> SimulationScenarioMetadata:
    _validate_window_params(req.window_before_seconds, req.window_after_seconds, req.step_seconds)
    acquired = _generation_semaphore.acquire(timeout=2.0)
    if not acquired:
        raise SimulationOverloadError("Simulation generator is busy; please retry shortly.")
    try:
        payload = _load_archived_demo_payload()
        records = [SatelliteRecord.model_validate(item) for item in payload["records"]]
        if len(records) != 2:
            raise SimulationUnavailableError("Archived demo fixture must contain exactly 2 records.")
        event = ConjunctionEvent.model_validate(payload["expected_event"])
        ref_time = datetime.fromisoformat(payload["reference_time_utc"].replace("Z", "+00:00"))
        completeness = ScreeningCompleteness.COMPLETE
        risk = risk_service.assess_conjunction(
            event,
            screening_completeness=completeness,
            reference_time=ref_time,
        )
        risk_cls = risk.risk_classification.value if risk.risk_classification is not None else None
        conf = risk.data_confidence.confidence_level.value if risk.data_confidence is not None else None

        return _construct_scenario_sync(
            session_id=session_id,
            mode=req.mode,
            source_type=SimulationSourceType.ARCHIVED_DEMO,
            source_label=str(payload.get("label") or "Archived prediction — December 2026 orbital snapshot"),
            event=event,
            completeness=completeness,
            eval_ref_time=ref_time,
            rec_a=records[0],
            rec_b=records[1],
            dataset_id=payload.get("source_dataset_id"),
            job_id=None,
            window_before_seconds=req.window_before_seconds,
            window_after_seconds=req.window_after_seconds,
            step_seconds=req.step_seconds,
            risk_score=risk.risk_score,
            risk_classification=str(risk_cls) if risk_cls is not None else None,
            scientific_confidence=str(conf) if conf is not None else None,
        )
    finally:
        _generation_semaphore.release()


def _get_stored_scenario(scenario_id: str, session_id: Optional[str] = None) -> _StoredScenario:
    now_mono = time.monotonic()
    with _scenario_lock:
        item = _scenarios.get(scenario_id)
        if item is None:
            raise SimulationNotFoundError(f"Simulation scenario '{scenario_id}' not found.")
        if item.session_id is not None and session_id != item.session_id:
            raise SimulationAccessDeniedError("Simulation scenario belongs to a different session.")
        if now_mono >= item.expires_monotonic:
            _scenarios.pop(scenario_id, None)
            raise SimulationExpiredError(f"Simulation scenario '{scenario_id}' has expired.")
        _scenarios.move_to_end(scenario_id)
        return item


def get_scenario_metadata(scenario_id: str, session_id: Optional[str] = None) -> SimulationScenarioMetadata:
    return _get_stored_scenario(scenario_id, session_id=session_id).metadata


def get_scenario_trajectory(
    scenario_id: str,
    frame: SimulationFrame = SimulationFrame.GCRS,
    session_id: Optional[str] = None,
) -> SimulationTrajectoryResponse:
    item = _get_stored_scenario(scenario_id, session_id=session_id)
    return SimulationTrajectoryResponse(
        scenario_id=item.scenario_id,
        mode=item.metadata.mode,
        frame=frame,
        window_start_utc=item.window_start_utc,
        window_end_utc=item.window_end_utc,
        tca_utc=item.tca_utc,
        step_seconds=item.metadata.step_seconds,
        sample_count=len(item.samples),
        valid_sample_count=item.valid_sample_count,
        invalid_sample_count=item.invalid_sample_count,
        minimum_sampled_separation_km=item.minimum_sampled_separation_km,
        minimum_sampled_separation_t_rel_s=item.minimum_sampled_separation_t_rel_s,
        samples=item.samples,
        warnings=item.metadata.warnings,
    )


def delete_scenario(scenario_id: str, session_id: Optional[str] = None) -> SimulationDeleteResponse:
    with _scenario_lock:
        item = _scenarios.get(scenario_id)
        if item is None:
            raise SimulationNotFoundError(f"Simulation scenario '{scenario_id}' not found.")
        if item.session_id is not None and session_id != item.session_id:
            raise SimulationAccessDeniedError("Simulation scenario belongs to a different session.")
        _scenarios.pop(scenario_id, None)
    return SimulationDeleteResponse(scenario_id=scenario_id, deleted=True)


def get_capabilities() -> SimulationCapabilitiesResponse:
    demo_available = Path(config.SIMULATION_ARCHIVED_DEMO_PATH).is_file()
    demo_label = "Archived prediction — December 2026 orbital snapshot"
    if demo_available:
        try:
            payload = _load_archived_demo_payload()
            demo_label = str(payload.get("label") or demo_label)
        except Exception:
            pass
    return SimulationCapabilitiesResponse(
        max_half_window_seconds=config.SIMULATION_MAX_HALF_WINDOW_SECONDS,
        min_step_seconds=config.SIMULATION_MIN_STEP_SECONDS,
        max_step_seconds=config.SIMULATION_MAX_STEP_SECONDS,
        default_window_before_seconds=config.SIMULATION_DEFAULT_WINDOW_BEFORE_SECONDS,
        default_window_after_seconds=config.SIMULATION_DEFAULT_WINDOW_AFTER_SECONDS,
        default_step_seconds=config.SIMULATION_DEFAULT_STEP_SECONDS,
        max_samples_per_scenario=config.SIMULATION_MAX_SAMPLES_PER_SCENARIO,
        max_scenarios=config.SIMULATION_MAX_SCENARIOS,
        scenario_ttl_seconds=config.SIMULATION_SCENARIO_TTL_SECONDS,
        archived_demo_available=demo_available,
        archived_demo_label=demo_label,
        supported_modes=[
            SimulationMode.PREDICTED_CLOSE_APPROACH,
            SimulationMode.HYPOTHETICAL_COLLISION,
        ],
        supported_frames=[
            SimulationFrame.GCRS,
            SimulationFrame.ENCOUNTER_LOCAL,
            SimulationFrame.ITRF,
        ],
    )


@compute_engine.coordinated("simulation", SimulationOverloadError)
def compute_avoidance_for_scenario(
    scenario_id: str,
    req: SimulationAvoidanceRequest,
    session_id: Optional[str] = None,
) -> SimulationAvoidanceResponse:
    item = _get_stored_scenario(scenario_id, session_id=session_id)
    if item.metadata.mode != SimulationMode.PREDICTED_CLOSE_APPROACH:
        raise SimulationValidationError(
            "Avoidance maneuvers require a genuine Mode A scenario; counterfactual Mode B trajectories cannot be used as orbital evidence."
        )
    if req.target_role not in item.metadata.step10_avoidance.maneuverable_roles:
        raise SimulationValidationError(
            f"Target role '{req.target_role.value}' is not maneuverable (debris/inactive objects cannot execute avoidance burns)."
        )

    dv_mag_check = math.sqrt(
        req.radial_m_s ** 2 + req.along_track_m_s ** 2 + req.cross_track_m_s ** 2
    )
    if dv_mag_check <= 1e-6:
        raise SimulationValidationError("At least one non-zero RTN delta-v component is required.")

    target_rec = item.rec_a if req.target_role == SimulationObjectRole.PRIMARY else item.rec_b
    sat_target, err_t = orbit_service.get_or_build_earth_satellite(target_rec)
    if sat_target is None:
        raise SimulationUnavailableError(f"Target object SGP4 initialization failed: {err_t}")

    burn_utc = item.tca_utc - timedelta(seconds=float(req.lead_time_seconds))
    burn_t_rel_s = -float(req.lead_time_seconds)
    ts = satellite_service.get_shared_timescale()
    t_burn = ts.from_datetime(burn_utc)
    geo_burn = sat_target.at(t_burn)
    r0_km = np.asarray(geo_burn.position.km, dtype=np.float64)
    v0_km_s = np.asarray(geo_burn.velocity.km_per_s, dtype=np.float64)
    if not (np.isfinite(r0_km).all() and np.isfinite(v0_km_s).all()):
        raise SimulationUnavailableError("SGP4 propagation at maneuver burn epoch produced non-finite state.")

    dv_summary = maneuver_dynamics.resolve_delta_v(
        r0_km,
        v0_km_s,
        ManeuverDeltaVInput(
            radial_m_s=float(req.radial_m_s),
            along_track_m_s=float(req.along_track_m_s),
            cross_track_m_s=float(req.cross_track_m_s),
        ),
    )
    dv_km_s = np.array(
        [
            dv_summary.gcrs_vx_km_s,
            dv_summary.gcrs_vy_km_s,
            dv_summary.gcrs_vz_km_s,
        ],
        dtype=np.float64,
    )

    k_gcrs = maneuver_dynamics.compute_earth_symmetry_axis_gcrs(burn_utc)
    duration_sec = max(60.0, (item.window_end_utc - burn_utc).total_seconds() + 5.0)
    sol_base = maneuver_dynamics.integrate_orbit_dop853(
        start_utc=burn_utc,
        initial_r_km=r0_km,
        initial_v_km_s=v0_km_s,
        duration_seconds=duration_sec,
        dynamics_model=DynamicsModelType.CENTRAL_PLUS_J2,
        k_gcrs=k_gcrs,
    )
    sol_man = maneuver_dynamics.integrate_orbit_dop853(
        start_utc=burn_utc,
        initial_r_km=r0_km,
        initial_v_km_s=v0_km_s + dv_km_s,
        duration_seconds=duration_sec,
        dynamics_model=DynamicsModelType.CENTRAL_PLUS_J2,
        k_gcrs=k_gcrs,
    )

    valid_samples = [s for s in item.samples if s.valid and s.primary_gcrs_km is not None and s.secondary_gcrs_km is not None]
    if not valid_samples:
        raise SimulationUnavailableError("Scenario contains no valid trajectory samples for avoidance evaluation.")

    post_burn_times = [s.t_utc for s in valid_samples if s.t_utc >= burn_utc]
    diff_by_iso: Dict[str, np.ndarray] = {}
    if post_burn_times:
        pos_base, _ = sol_base.evaluate_timestamps(post_burn_times)
        pos_man, _ = sol_man.evaluate_timestamps(post_burn_times)
        rot_itrf_post = np.asarray(itrs.rotation_at(ts.from_datetimes(post_burn_times)), dtype=np.float64)
        for idx, dt_utc in enumerate(post_burn_times):
            diff_by_iso[dt_utc.isoformat()] = pos_man[idx] - pos_base[idx]
    else:
        rot_itrf_post = None

    avoidance_samples: List[SimulationAvoidanceSample] = []
    min_adj_sep: Optional[float] = None
    min_adj_tca_utc: datetime = item.tca_utc
    min_adj_t_rel: float = 0.0
    min_idx = 0

    rot_itrf_all = np.asarray(
        itrs.rotation_at(ts.from_datetimes([s.t_utc for s in valid_samples])),
        dtype=np.float64,
    )

    for idx, s in enumerate(valid_samples):
        r_pri = np.array(s.primary_gcrs_km, dtype=np.float64)
        r_sec = np.array(s.secondary_gcrs_km, dtype=np.float64)
        orig_sep = float(s.separation_km if s.separation_km is not None else np.linalg.norm(r_sec - r_pri))

        delta_pos = diff_by_iso.get(s.t_utc.isoformat())
        post_burn = delta_pos is not None
        if req.target_role == SimulationObjectRole.PRIMARY:
            r_adj = r_pri + delta_pos if delta_pos is not None else r_pri
            r_other = r_sec
        else:
            r_adj = r_sec + delta_pos if delta_pos is not None else r_sec
            r_other = r_pri

        adj_sep = float(np.linalg.norm(r_adj - r_other))
        r_adj_local = item.rot_local @ (r_adj - item.origin_gcrs)
        r_adj_itrf = rot_itrf_all[:, :, idx] @ r_adj

        if min_adj_sep is None or adj_sep < min_adj_sep:
            min_adj_sep = adj_sep
            min_adj_tca_utc = s.t_utc
            min_adj_t_rel = float(s.t_rel_tca_seconds)
            min_idx = idx

        avoidance_samples.append(
            SimulationAvoidanceSample(
                t_utc=s.t_utc,
                t_rel_tca_seconds=float(s.t_rel_tca_seconds),
                adjusted_gcrs_km=_tuple3(r_adj),
                adjusted_local_km=_tuple3(r_adj_local),
                adjusted_itrf_km=_tuple3(r_adj_itrf),
                adjusted_separation_km=adj_sep,
                original_separation_km=orig_sep,
                post_burn=post_burn,
            )
        )

    at_boundary = min_idx == 0 or min_idx == len(avoidance_samples) - 1

    # Continuous golden-section refinement around the discrete minimum sample
    other_rec = item.rec_b if req.target_role == SimulationObjectRole.PRIMARY else item.rec_a
    sat_other, err_o = orbit_service.get_or_build_earth_satellite(other_rec)
    if sat_other is not None and len(avoidance_samples) >= 3:
        lo_idx = max(0, min_idx - 1)
        hi_idx = min(len(avoidance_samples) - 1, min_idx + 1)
        t_lo_dt = valid_samples[lo_idx].t_utc
        t_hi_dt = valid_samples[hi_idx].t_utc
        span_s = (t_hi_dt - t_lo_dt).total_seconds()
        if span_s > 1e-3 and t_lo_dt >= burn_utc:
            def _eval_sep_at_offset(sec_from_lo: float) -> float:
                dt_eval = t_lo_dt + timedelta(seconds=sec_from_lo)
                t_sf = ts.from_datetime(dt_eval)
                r_t = np.asarray(sat_target.at(t_sf).position.km, dtype=np.float64)
                r_o = np.asarray(sat_other.at(t_sf).position.km, dtype=np.float64)
                p_b, _ = sol_base.evaluate_timestamps([dt_eval])
                p_m, _ = sol_man.evaluate_timestamps([dt_eval])
                return float(np.linalg.norm((r_t + (p_m[0] - p_b[0])) - r_o))

            phi = (math.sqrt(5.0) - 1.0) / 2.0
            a = 0.0
            b = span_s
            c = b - phi * (b - a)
            d = a + phi * (b - a)
            fc = _eval_sep_at_offset(c)
            fd = _eval_sep_at_offset(d)
            for _ in range(22):
                if fc < fd:
                    b = d
                    d = c
                    fd = fc
                    c = b - phi * (b - a)
                    fc = _eval_sep_at_offset(c)
                else:
                    a = c
                    c = d
                    fc = fd
                    d = a + phi * (b - a)
                    fd = _eval_sep_at_offset(d)
                if (b - a) < 1e-3:
                    break
            best_off = 0.5 * (a + b)
            refined_sep = _eval_sep_at_offset(best_off)
            if math.isfinite(refined_sep) and (min_adj_sep is None or refined_sep <= min_adj_sep):
                min_adj_sep = refined_sep
                min_adj_tca_utc = t_lo_dt + timedelta(seconds=best_off)
                min_adj_t_rel = (min_adj_tca_utc - item.tca_utc).total_seconds()
                at_boundary = (
                    abs(min_adj_t_rel - valid_samples[0].t_rel_tca_seconds) < 1e-3
                    or abs(min_adj_t_rel - valid_samples[-1].t_rel_tca_seconds) < 1e-3
                )

    orig_miss = float(item.metadata.source.original_miss_distance_km)
    adj_miss = float(min_adj_sep if min_adj_sep is not None else orig_miss)

    limitations = [
        "Impulsive delta-v trajectory uses DOP853 numerical integration with Central + J2 gravity differential perturbation.",
        "Omitted perturbations (drag, SRP, third-body gravity, thrust duration) and covariance dispersion are not modeled.",
        "Theoretical maneuverability does not verify operational spacecraft authority, fuel reserves, or ground command approval.",
    ]
    if at_boundary:
        limitations.append(
            "Adjusted minimum separation occurred at the simulation window boundary; the true post-maneuver closest approach may lie outside this window."
        )

    response = SimulationAvoidanceResponse(
        scenario_id=scenario_id,
        target_role=req.target_role,
        target_norad_cat_id=target_rec.norad_cat_id,
        target_object_name=target_rec.object_name,
        maneuver_burn_utc=burn_utc,
        maneuver_burn_t_rel_s=burn_t_rel_s,
        delta_v_rtn_m_s=(float(req.radial_m_s), float(req.along_track_m_s), float(req.cross_track_m_s)),
        delta_v_gcrs_m_s=(
            float(dv_km_s[0] * 1000.0),
            float(dv_km_s[1] * 1000.0),
            float(dv_km_s[2] * 1000.0),
        ),
        delta_v_magnitude_m_s=float(np.linalg.norm(dv_km_s) * 1000.0),
        dynamics_model=DynamicsModelType.CENTRAL_PLUS_J2.value,
        original_miss_distance_km=orig_miss,
        adjusted_miss_distance_km=adj_miss,
        miss_distance_change_km=adj_miss - orig_miss,
        original_tca_utc=item.tca_utc,
        adjusted_tca_utc=min_adj_tca_utc,
        adjusted_tca_t_rel_s=min_adj_t_rel,
        adjusted_minimum_at_window_boundary=at_boundary,
        secondary_screening_status=SecondaryScreeningStatus.NOT_PERFORMED,
        secondary_screening_note=(
            "Secondary full-catalog screening was not performed in Simulation Lab; "
            "an increased miss distance for this pair does not establish global orbital safety."
        ),
        maneuver_authority_note=(
            "Active satellite category permits theoretical maneuver modeling; fuel reserves and operational command authority are unverified."
        ),
        limitations=limitations,
        samples=avoidance_samples,
    )

    with _scenario_lock:
        item.avoidance = response
    return response


def clear_avoidance_for_scenario(
    scenario_id: str,
    session_id: Optional[str] = None,
) -> SimulationDeleteResponse:
    item = _get_stored_scenario(scenario_id, session_id=session_id)
    with _scenario_lock:
        item.avoidance = None
    return SimulationDeleteResponse(scenario_id=scenario_id, deleted=True)


def get_avoidance_for_scenario(
    scenario_id: str,
    session_id: Optional[str] = None,
) -> Optional[SimulationAvoidanceResponse]:
    """Read-only helper returning the current avoidance result with session & TTL checks."""
    item = _get_stored_scenario(scenario_id, session_id=session_id)
    return item.avoidance


def compute_scenario_version(meta: SimulationScenarioMetadata) -> str:
    raw = f"{meta.scenario_id}:{meta.mode.value}:{meta.created_at_utc.isoformat()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def compute_avoidance_version(avoidance: Optional[SimulationAvoidanceResponse]) -> str:
    if avoidance is None:
        return "none"
    raw = (
        f"{avoidance.scenario_id}:{avoidance.target_role.value}:"
        f"{avoidance.maneuver_burn_utc.isoformat()}:{avoidance.delta_v_rtn_m_s}:"
        f"{avoidance.adjusted_miss_distance_km:.8f}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
