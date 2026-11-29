import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from skyfield.framelib import itrs

from app import config
from app.models.maneuver import (
    ContinuousDomainStatus,
    DynamicsModelType,
    IntegrationStatus,
    ManeuverDeltaVInput,
    ManeuverDeltaVSummary,
    ManeuverInputFrame,
)
from app.services import satellite_service
from app.services.orbit_service import InvalidParametersError, normalize_utc_timestamp

MU_EARTH_KM3_S2 = 398600.4418
RE_EARTH_KM = 6378.137
WGS84_FLATTENING = 1.0 / 298.257223563
RB_EARTH_KM = RE_EARTH_KM * (1.0 - WGS84_FLATTENING)
J2_EARTH = 1.08262668e-3


class _EvaluationBudgetExceeded(RuntimeError):
    pass


class _StepBudgetExceeded(RuntimeError):
    pass


class _MemoryBudgetExceeded(RuntimeError):
    pass


class _NonFiniteStateError(RuntimeError):
    pass


@dataclass(frozen=True)
class ContinuousDomainValidationResult:
    status: ContinuousDomainStatus
    last_valid_t_sec: float
    violating_interval_t_sec: Optional[Tuple[float, float]]
    termination_t_sec: Optional[float]
    termination_time_uncertainty_sec: Optional[float]
    reason: Optional[str]
    intervals_checked: int
    max_depth_reached: int


def _build_bernstein_product_matrix(deg: int = 7) -> np.ndarray:
    out_deg = 2 * deg
    mat = np.zeros((out_deg + 1, deg + 1, deg + 1), dtype=np.float64)
    for m in range(out_deg + 1):
        c_out = math.comb(out_deg, m)
        for i in range(max(0, m - deg), min(deg, m) + 1):
            j = m - i
            mat[m, i, j] = (math.comb(deg, i) * math.comb(deg, j)) / c_out
    return mat


_BERN_PROD_7_14 = _build_bernstein_product_matrix(7)


class IntegratedOrbitSolution:
    __slots__ = (
        "_start_utc",
        "_duration_seconds",
        "_sol",
        "_status",
        "_domain_status",
        "_termination_time_utc",
        "_termination_time_uncertainty_sec",
        "_termination_reason",
        "_solver_evals",
        "_initial_y",
        "_final_y",
        "_final_t_sec",
        "_validated_interval_end_seconds",
        "_violating_interval_t_sec",
        "_step_count",
        "_max_batch_samples",
        "_frozen",
        "__weakref__",
    )

    def __init__(
        self,
        start_utc: datetime,
        duration_seconds: float,
        sol: Optional[object],
        status: IntegrationStatus,
        domain_status: ContinuousDomainStatus,
        termination_time_utc: Optional[datetime],
        termination_reason: Optional[str],
        solver_evals: int,
        initial_y: np.ndarray,
        final_y: Optional[np.ndarray],
        final_t_sec: float,
        step_count: int = 0,
        validated_interval_end_seconds: Optional[float] = None,
        termination_time_uncertainty_sec: Optional[float] = None,
        violating_interval_t_sec: Optional[Tuple[float, float]] = None,
        max_batch_samples: Optional[int] = None,
    ) -> None:
        object.__setattr__(self, "_frozen", False)
        self._start_utc = normalize_utc_timestamp(start_utc)
        self._duration_seconds = float(duration_seconds)
        self._sol = sol
        self._status = status
        self._domain_status = domain_status
        self._termination_time_utc = termination_time_utc
        self._termination_time_uncertainty_sec = (
            float(termination_time_uncertainty_sec) if termination_time_uncertainty_sec is not None else None
        )
        self._termination_reason = termination_reason
        self._solver_evals = int(solver_evals)
        iy = np.array(initial_y, dtype=np.float64, copy=True)
        iy.setflags(write=False)
        self._initial_y = iy
        if final_y is not None:
            fy = np.array(final_y, dtype=np.float64, copy=True)
            fy.setflags(write=False)
            self._final_y: Optional[np.ndarray] = fy
        else:
            self._final_y = None
        self._final_t_sec = float(final_t_sec)
        if validated_interval_end_seconds is None:
            self._validated_interval_end_seconds = (
                float(final_t_sec)
                if (status == IntegrationStatus.COMPLETED and domain_status == ContinuousDomainStatus.VALID)
                else 0.0
            )
        else:
            self._validated_interval_end_seconds = float(validated_interval_end_seconds)
        self._violating_interval_t_sec = violating_interval_t_sec
        self._step_count = int(step_count)
        self._max_batch_samples = (
            config.MANEUVER_MAX_BATCH_EVAL_SAMPLES if max_batch_samples is None else int(max_batch_samples)
        )
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(f"IntegratedOrbitSolution is immutable; cannot modify '{name}'.")
        object.__setattr__(self, name, value)

    @property
    def start_utc(self) -> datetime:
        return self._start_utc

    @property
    def duration_seconds(self) -> float:
        return self._duration_seconds

    @property
    def status(self) -> IntegrationStatus:
        return self._status

    @property
    def domain_status(self) -> ContinuousDomainStatus:
        return self._domain_status

    @property
    def termination_time_utc(self) -> Optional[datetime]:
        return self._termination_time_utc

    @property
    def termination_time_uncertainty_sec(self) -> Optional[float]:
        return self._termination_time_uncertainty_sec

    @property
    def termination_reason(self) -> Optional[str]:
        return self._termination_reason

    @property
    def solver_evals(self) -> int:
        return self._solver_evals

    @property
    def initial_y(self) -> np.ndarray:
        return self._initial_y.copy()

    @property
    def final_y(self) -> Optional[np.ndarray]:
        return self._final_y.copy() if self._final_y is not None else None

    @property
    def final_t_sec(self) -> float:
        return self._final_t_sec

    @property
    def validated_interval_end_seconds(self) -> float:
        return self._validated_interval_end_seconds

    @property
    def violating_interval_t_sec(self) -> Optional[Tuple[float, float]]:
        return self._violating_interval_t_sec

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def has_dense_output(self) -> bool:
        return self._sol is not None

    def estimated_memory_bytes(self) -> int:
        sol_bytes = 0
        if self._sol is not None:
            ts = getattr(self._sol, "ts", None)
            if isinstance(ts, np.ndarray):
                sol_bytes += ts.nbytes
            interps = getattr(self._sol, "interpolants", None)
            if interps is not None:
                for seg in interps:
                    f_arr = getattr(seg, "F", None)
                    y_arr = getattr(seg, "y_old", None)
                    if isinstance(f_arr, np.ndarray):
                        sol_bytes += f_arr.nbytes
                    if isinstance(y_arr, np.ndarray):
                        sol_bytes += y_arr.nbytes
                    sol_bytes += 128
        if sol_bytes == 0:
            sol_bytes = max(0, self._step_count) * 480
        return 4096 + sol_bytes

    def evaluate_elapsed(self, t_sec: Union[float, Sequence[float], np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if self._sol is None:
            raise InvalidParametersError(
                "Dense-output trajectory is unavailable because integration did not produce a valid solution."
            )
        is_scalar = np.ndim(t_sec) == 0
        t_arr = np.atleast_1d(np.asarray(t_sec, dtype=np.float64))
        if t_arr.ndim != 1 or t_arr.size == 0:
            raise InvalidParametersError("Evaluation elapsed seconds must be a non-empty 1D sequence or scalar.")
        if not np.isfinite(t_arr).all():
            raise InvalidParametersError("Evaluation elapsed seconds must be finite.")
        if t_arr.size > self._max_batch_samples:
            raise InvalidParametersError(
                f"Evaluation batch size ({t_arr.size}) exceeds MANEUVER_MAX_BATCH_EVAL_SAMPLES ({self._max_batch_samples})."
            )
        lo = min(0.0, self._validated_interval_end_seconds)
        hi = max(0.0, self._validated_interval_end_seconds)
        if np.any(t_arr < lo - 1e-9) or np.any(t_arr > hi + 1e-9):
            raise InvalidParametersError(
                f"Evaluation timestamp outside validated interval [{lo:.6f}, {hi:.6f}] seconds."
            )
        t_clipped = np.clip(t_arr, lo, hi)
        y_out = np.asarray(self._sol(t_clipped), dtype=np.float64)
        if y_out.ndim == 1:
            y_out = y_out[:, None]
        if not np.isfinite(y_out).all():
            raise InvalidParametersError("Dense-output evaluation produced non-finite state values.")
        pos = y_out[:3, :].T.copy()
        vel = y_out[3:, :].T.copy()
        if is_scalar:
            return pos[0], vel[0]
        return pos, vel

    def evaluate_timestamps(self, timestamps_utc: Sequence[datetime]) -> Tuple[np.ndarray, np.ndarray]:
        if not timestamps_utc:
            raise InvalidParametersError("timestamps_utc must not be empty.")
        if len(timestamps_utc) > self._max_batch_samples:
            raise InvalidParametersError(
                f"Evaluation timestamp count ({len(timestamps_utc)}) exceeds MANEUVER_MAX_BATCH_EVAL_SAMPLES."
            )
        t_sec = np.array(
            [(normalize_utc_timestamp(dt) - self._start_utc).total_seconds() for dt in timestamps_utc],
            dtype=np.float64,
        )
        return self.evaluate_elapsed(t_sec)


def validate_utc_elapsed_consistency(t_start: datetime, t_end: datetime) -> float:
    ts_start = normalize_utc_timestamp(t_start)
    ts_end = normalize_utc_timestamp(t_end)
    dt_civil = (ts_end - ts_start).total_seconds()
    ts = satellite_service.get_shared_timescale()
    tai_start = float(ts.from_datetime(ts_start).tai)
    tai_end = float(ts.from_datetime(ts_end).tai)
    dt_tai = (tai_end - tai_start) * 86400.0
    if abs(dt_tai - dt_civil) > 1e-3:
        raise InvalidParametersError(
            f"Interval [{ts_start.isoformat()}, {ts_end.isoformat()}] spans a UTC leap-second discontinuity "
            f"(civil={dt_civil:.6f}s, TAI={dt_tai:.6f}s)."
        )
    return dt_civil


def compute_earth_symmetry_axis_gcrs(epoch_utc: datetime) -> np.ndarray:
    t_utc = normalize_utc_timestamp(epoch_utc)
    ts = satellite_service.get_shared_timescale()
    t_sf = ts.from_datetime(t_utc)
    rot_gcrs_to_itrs = np.asarray(itrs.rotation_at(t_sf), dtype=np.float64)
    k_vec = rot_gcrs_to_itrs[2, :].copy()
    norm = float(np.linalg.norm(k_vec))
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-9:
        raise InvalidParametersError("Failed to compute valid Earth symmetry axis in GCRS.")
    return k_vec / norm


def validate_earth_axis(k_gcrs: np.ndarray) -> np.ndarray:
    k_arr = np.asarray(k_gcrs, dtype=np.float64)
    if k_arr.shape != (3,) or not np.isfinite(k_arr).all():
        raise InvalidParametersError("Earth symmetry axis must be a finite 3-vector.")
    norm = float(np.linalg.norm(k_arr))
    if abs(norm - 1.0) > 1e-6:
        raise InvalidParametersError(f"Earth symmetry axis must be unit length, got norm={norm}.")
    return k_arr / norm


def wgs84_surface_margin(r_km: np.ndarray, k_gcrs: np.ndarray) -> float:
    z = float(np.dot(r_km, k_gcrs))
    r_sq = float(np.dot(r_km, r_km))
    r_eq_sq = max(0.0, r_sq - z * z)
    return (r_eq_sq / (RE_EARTH_KM * RE_EARTH_KM)) + ((z * z) / (RB_EARTH_KM * RB_EARTH_KM)) - 1.0


def validate_orbital_state(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    k_gcrs: np.ndarray,
    min_radius_km: Optional[float] = None,
    max_radius_km: Optional[float] = None,
) -> None:
    if r_km.shape != (3,) or v_km_s.shape != (3,):
        raise InvalidParametersError("State vectors must have shape (3,).")
    if not (np.isfinite(r_km).all() and np.isfinite(v_km_s).all()):
        raise InvalidParametersError("Orbital state vectors must be finite.")
    k_unit = validate_earth_axis(k_gcrs)
    rho = float(np.linalg.norm(r_km))
    if rho <= 1e-6:
        raise InvalidParametersError("Position magnitude must be > 0.")
    if wgs84_surface_margin(r_km, k_unit) <= 0.0:
        raise InvalidParametersError("Initial orbital state intersects or lies inside the WGS84 Earth surface.")
    r_min = config.MANEUVER_MIN_SUPPORTED_RADIUS_KM if min_radius_km is None else float(min_radius_km)
    r_max = config.MANEUVER_MAX_SUPPORTED_RADIUS_KM if max_radius_km is None else float(max_radius_km)
    if rho < r_min or rho > r_max:
        raise InvalidParametersError(
            f"Orbital radius {rho:.3f} km is outside supported domain [{r_min:.3f}, {r_max:.3f}] km."
        )
    speed = float(np.linalg.norm(v_km_s))
    if not math.isfinite(speed) or speed <= 1e-6:
        raise InvalidParametersError("Velocity magnitude must be positive and finite.")
    h_vec = np.cross(r_km, v_km_s)
    if float(np.linalg.norm(h_vec)) <= 1e-6:
        raise InvalidParametersError("Degenerate orbital angular momentum (r x v near zero).")


def build_rtn_basis(r_km: np.ndarray, v_km_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if r_km.shape != (3,) or v_km_s.shape != (3,):
        raise InvalidParametersError("RTN basis requires 3D position and velocity vectors.")
    if not (np.isfinite(r_km).all() and np.isfinite(v_km_s).all()):
        raise InvalidParametersError("RTN basis requires finite position and velocity vectors.")
    r_norm = float(np.linalg.norm(r_km))
    if r_norm <= 1e-6:
        raise InvalidParametersError("Cannot construct RTN basis for near-zero position vector.")
    h_vec = np.cross(r_km, v_km_s)
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm <= 1e-6:
        raise InvalidParametersError("Cannot construct RTN basis for degenerate angular momentum.")
    r_hat = r_km / r_norm
    n_hat = h_vec / h_norm
    t_raw = np.cross(n_hat, r_hat)
    t_norm = float(np.linalg.norm(t_raw))
    if t_norm <= 1e-9:
        raise InvalidParametersError("Degenerate transverse vector in RTN basis construction.")
    t_hat = t_raw / t_norm

    if (
        abs(float(np.dot(r_hat, t_hat))) > 1e-10
        or abs(float(np.dot(r_hat, n_hat))) > 1e-10
        or abs(float(np.dot(t_hat, n_hat))) > 1e-10
        or abs(float(np.dot(np.cross(r_hat, t_hat), n_hat)) - 1.0) > 1e-10
    ):
        raise InvalidParametersError("Constructed RTN basis failed orthonormality or right-handedness check.")
    return r_hat, t_hat, n_hat


def resolve_delta_v(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    dv_input: ManeuverDeltaVInput,
    max_delta_v_m_s: Optional[float] = None,
) -> ManeuverDeltaVSummary:
    rtn_vals = (dv_input.radial_m_s, dv_input.along_track_m_s, dv_input.cross_track_m_s)
    gcrs_vals = (dv_input.gcrs_x_m_s, dv_input.gcrs_y_m_s, dv_input.gcrs_z_m_s)
    has_rtn = any(x is not None for x in rtn_vals)
    has_gcrs = any(x is not None for x in gcrs_vals)
    if has_rtn and has_gcrs:
        raise InvalidParametersError("Conflicting maneuver inputs: specify either RTN or GCRS delta-v, not both.")

    r_hat, t_hat, n_hat = build_rtn_basis(r_km, v_km_s)

    if has_gcrs:
        gx = float(dv_input.gcrs_x_m_s or 0.0)
        gy = float(dv_input.gcrs_y_m_s or 0.0)
        gz = float(dv_input.gcrs_z_m_s or 0.0)
        dv_gcrs_m_s = np.array([gx, gy, gz], dtype=np.float64)
        if not np.isfinite(dv_gcrs_m_s).all():
            raise InvalidParametersError("GCRS delta-v components must be finite.")
        dv_r = float(np.dot(dv_gcrs_m_s, r_hat))
        dv_t = float(np.dot(dv_gcrs_m_s, t_hat))
        dv_n = float(np.dot(dv_gcrs_m_s, n_hat))
        input_frame = ManeuverInputFrame.GCRS
    else:
        dv_r = float(dv_input.radial_m_s or 0.0)
        dv_t = float(dv_input.along_track_m_s or 0.0)
        dv_n = float(dv_input.cross_track_m_s or 0.0)
        if not (math.isfinite(dv_r) and math.isfinite(dv_t) and math.isfinite(dv_n)):
            raise InvalidParametersError("RTN delta-v components must be finite.")
        dv_gcrs_m_s = dv_r * r_hat + dv_t * t_hat + dv_n * n_hat
        input_frame = ManeuverInputFrame.RTN

    mag_m_s = float(np.linalg.norm(dv_gcrs_m_s))
    if not math.isfinite(mag_m_s):
        raise InvalidParametersError("Delta-v magnitude must be finite.")
    dv_lim = config.MANEUVER_MAX_DELTA_V_M_S if max_delta_v_m_s is None else float(max_delta_v_m_s)
    if not math.isfinite(dv_lim) or dv_lim <= 0.0:
        raise InvalidParametersError("max_delta_v_m_s must be finite and > 0.")
    if mag_m_s > dv_lim:
        raise InvalidParametersError(
            f"Delta-v magnitude {mag_m_s:.3f} m/s exceeds configured limit {dv_lim:.3f} m/s."
        )

    dv_gcrs_km_s = dv_gcrs_m_s * 1e-3
    return ManeuverDeltaVSummary(
        input_frame=input_frame,
        radial_m_s=dv_r,
        along_track_m_s=dv_t,
        cross_track_m_s=dv_n,
        gcrs_x_m_s=float(dv_gcrs_m_s[0]),
        gcrs_y_m_s=float(dv_gcrs_m_s[1]),
        gcrs_z_m_s=float(dv_gcrs_m_s[2]),
        gcrs_vx_km_s=float(dv_gcrs_km_s[0]),
        gcrs_vy_km_s=float(dv_gcrs_km_s[1]),
        gcrs_vz_km_s=float(dv_gcrs_km_s[2]),
        magnitude_m_s=mag_m_s,
        magnitude_km_s=mag_m_s * 1e-3,
    )


def acceleration_central_gravity(r_km: np.ndarray, mu: float = MU_EARTH_KM3_S2) -> np.ndarray:
    rho_sq = float(np.dot(r_km, r_km))
    rho = math.sqrt(rho_sq)
    return -(mu / (rho_sq * rho)) * r_km


def acceleration_j2(
    r_km: np.ndarray,
    k_gcrs: np.ndarray,
    mu: float = MU_EARTH_KM3_S2,
    re: float = RE_EARTH_KM,
    j2: float = J2_EARTH,
) -> np.ndarray:
    rho_sq = float(np.dot(r_km, r_km))
    rho = math.sqrt(rho_sq)
    z = float(np.dot(r_km, k_gcrs))
    z_ratio_sq = (z * z) / rho_sq
    coeff = (1.5 * j2 * mu * re * re) / (rho_sq * rho_sq * rho)
    return coeff * ((5.0 * z_ratio_sq - 1.0) * r_km - 2.0 * z * k_gcrs)


def specific_mechanical_energy(
    r_km: np.ndarray,
    v_km_s: np.ndarray,
    dynamics_model: DynamicsModelType,
    k_gcrs: np.ndarray,
    mu: float = MU_EARTH_KM3_S2,
    re: float = RE_EARTH_KM,
    j2: float = J2_EARTH,
) -> float:
    rho = float(np.linalg.norm(r_km))
    v_sq = float(np.dot(v_km_s, v_km_s))
    energy = 0.5 * v_sq - mu / rho
    if dynamics_model == DynamicsModelType.CENTRAL_PLUS_J2:
        z = float(np.dot(r_km, k_gcrs))
        u_j2 = (0.5 * j2 * mu * re * re / (rho ** 3)) * (3.0 * (z * z) / (rho * rho) - 1.0)
        energy += u_j2
    return energy


def _validate_solver_params(
    rtol: float,
    atol_pos: float,
    atol_vel: float,
    max_step: float,
    max_evals: int,
) -> None:
    if not (math.isfinite(rtol) and 1e-13 <= rtol <= 1e-4):
        raise InvalidParametersError(f"rtol must be finite and in [1e-13, 1e-4], got {rtol!r}.")
    if not (math.isfinite(atol_pos) and 1e-13 <= atol_pos <= 1e-3):
        raise InvalidParametersError(f"atol_pos_km must be finite and in [1e-13, 1e-3], got {atol_pos!r}.")
    if not (math.isfinite(atol_vel) and 1e-15 <= atol_vel <= 1e-6):
        raise InvalidParametersError(f"atol_vel_km_s must be finite and in [1e-15, 1e-6], got {atol_vel!r}.")
    if not (math.isfinite(max_step) and 0.1 <= max_step <= 300.0):
        raise InvalidParametersError(f"max_step_seconds must be finite and in [0.1, 300.0], got {max_step!r}.")
    if max_evals < 100 or max_evals > 2000000:
        raise InvalidParametersError(f"max_evaluations must be in [100, 2000000], got {max_evals!r}.")


_BERN_EVAL_X = np.linspace(0.0, 1.0, 9, dtype=np.float64)
_BERN_EVAL_MAT_7 = np.array(
    [
        [math.comb(7, k) * (x ** k) * ((1.0 - x) ** (7 - k)) for x in _BERN_EVAL_X]
        for k in range(8)
    ],
    dtype=np.float64,
)


def _dop853_segments_to_bernstein7_batch(y_old_r: np.ndarray, f_r: np.ndarray) -> np.ndarray:
    n_seg = y_old_r.shape[0]
    c = np.zeros((n_seg, 3, 1), dtype=np.float64)
    d = 0
    for i in range(f_r.shape[1] - 1, -1, -1):
        c = c + f_r[:, i, :3, None]
        c_next = np.zeros((n_seg, 3, d + 2), dtype=np.float64)
        if (f_r.shape[1] - 1 - i) % 2 == 0:
            weights = np.arange(1, d + 2, dtype=np.float64) / float(d + 1)
            c_next[:, :, 1:] = c * weights[None, None, :]
        else:
            weights = np.arange(d + 1, 0, -1, dtype=np.float64) / float(d + 1)
            c_next[:, :, :-1] = c * weights[None, None, :]
        c = c_next
        d += 1
    return c + y_old_r[:, :3, None]


def _eval_dop853_horner_batch(y_old_r: np.ndarray, f_r: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    n_seg = y_old_r.shape[0]
    n_pts = x_grid.shape[0]
    x = x_grid[None, None, :]
    y = np.zeros((n_seg, 3, n_pts), dtype=np.float64)
    for i in range(f_r.shape[1] - 1, -1, -1):
        y = y + f_r[:, i, :3, None]
        if (f_r.shape[1] - 1 - i) % 2 == 0:
            y = y * x
        else:
            y = y * (1.0 - x)
    return y + y_old_r[:, :3, None]


def _de_casteljau_split_batch(b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = b.shape[1]
    tri = b.copy()
    left = np.empty_like(b)
    right = np.empty_like(b)
    left[:, 0] = tri[:, 0]
    right[:, n - 1] = tri[:, n - 1]
    for k in range(1, n):
        tri[:, : n - k] = 0.5 * (tri[:, : n - k] + tri[:, 1 : n - k + 1])
        left[:, k] = tri[:, 0]
        right[:, n - 1 - k] = tri[:, n - 1 - k]
    return left, right


def _validate_continuous_domain(
    sol: object,
    t_nodes: np.ndarray,
    k_gcrs: np.ndarray,
    min_radius_km: float,
    max_radius_km: float,
    max_depth: Optional[int] = None,
    max_intervals: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
) -> ContinuousDomainValidationResult:
    if t_nodes.size < 2 or (t_nodes.size == 2 and t_nodes[0] == t_nodes[1]):
        t0 = float(t_nodes[0]) if t_nodes.size > 0 else 0.0
        return ContinuousDomainValidationResult(
            status=ContinuousDomainStatus.VALID,
            last_valid_t_sec=t0,
            violating_interval_t_sec=None,
            termination_t_sec=None,
            termination_time_uncertainty_sec=None,
            reason=None,
            intervals_checked=0,
            max_depth_reached=0,
        )

    eff_max_depth = config.MANEUVER_DOMAIN_MAX_SUBDIVISIONS if max_depth is None else int(max_depth)
    eff_max_intervals = config.MANEUVER_DOMAIN_MAX_INTERVALS if max_intervals is None else int(max_intervals)
    eff_timeout = config.MANEUVER_DOMAIN_TIMEOUT_SECONDS if timeout_seconds is None else float(timeout_seconds)

    interpolants = getattr(sol, "interpolants", None)
    if interpolants is None or len(interpolants) == 0:
        t0 = float(t_nodes[0])
        t1 = float(t_nodes[-1])
        return ContinuousDomainValidationResult(
            status=ContinuousDomainStatus.UNRESOLVED,
            last_valid_t_sec=t0,
            violating_interval_t_sec=(t0, t1),
            termination_t_sec=t0,
            termination_time_uncertainty_sec=abs(t1 - t0),
            reason="Dense-output interpolants are missing for continuous domain validation.",
            intervals_checked=0,
            max_depth_reached=0,
        )

    eps_mach = float(np.finfo(np.float64).eps)
    r_min_sq = float(min_radius_km) * float(min_radius_km)
    r_max_sq = float(max_radius_km) * float(max_radius_km)
    re_sq = RE_EARTH_KM * RE_EARTH_KM
    rb_sq = RB_EARTH_KM * RB_EARTH_KM
    r_dom_scale_sq = max(r_min_sq, r_max_sq)

    last_valid_t_sec = float(t_nodes[0])
    intervals_checked = 0
    max_depth_reached = 0
    t_wall0 = time.monotonic()

    n_seg = len(interpolants)
    valid_dop853 = all(
        hasattr(seg, "t_old")
        and hasattr(seg, "h")
        and isinstance(getattr(seg, "y_old", None), np.ndarray)
        and isinstance(getattr(seg, "F", None), np.ndarray)
        and seg.F.ndim == 2
        and seg.F.shape[0] == 7
        and seg.F.shape[1] >= 3
        and seg.y_old.shape[0] >= 3
        for seg in interpolants
    )
    if not valid_dop853:
        return ContinuousDomainValidationResult(
            status=ContinuousDomainStatus.UNRESOLVED,
            last_valid_t_sec=last_valid_t_sec,
            violating_interval_t_sec=(last_valid_t_sec, float(t_nodes[-1])),
            termination_t_sec=last_valid_t_sec,
            termination_time_uncertainty_sec=abs(float(t_nodes[-1]) - last_valid_t_sec),
            reason="Unsupported dense-output interpolant representation.",
            intervals_checked=0,
            max_depth_reached=0,
        )

    t_olds = np.array([float(seg.t_old) for seg in interpolants], dtype=np.float64)
    hs = np.array([float(seg.h) for seg in interpolants], dtype=np.float64)
    y_olds = np.array([seg.y_old[:3] for seg in interpolants], dtype=np.float64)
    f_mats = np.array([seg.F[:, :3] for seg in interpolants], dtype=np.float64)

    if (
        not np.isfinite(t_olds).all()
        or not np.isfinite(hs).all()
        or np.any(hs == 0.0)
        or not np.isfinite(y_olds).all()
        or not np.isfinite(f_mats).all()
    ):
        for seg_idx in range(n_seg):
            if (
                not math.isfinite(float(t_olds[seg_idx]))
                or not math.isfinite(float(hs[seg_idx]))
                or hs[seg_idx] == 0.0
                or not np.isfinite(y_olds[seg_idx]).all()
                or not np.isfinite(f_mats[seg_idx]).all()
            ):
                t_end_seg = float(t_olds[seg_idx] + hs[seg_idx]) if (math.isfinite(float(t_olds[seg_idx])) and math.isfinite(float(hs[seg_idx]))) else last_valid_t_sec
                return ContinuousDomainValidationResult(
                    status=ContinuousDomainStatus.UNRESOLVED,
                    last_valid_t_sec=last_valid_t_sec,
                    violating_interval_t_sec=(last_valid_t_sec, t_end_seg),
                    termination_t_sec=last_valid_t_sec,
                    termination_time_uncertainty_sec=abs(t_end_seg - last_valid_t_sec),
                    reason="Non-finite dense-output coefficients in continuous domain check.",
                    intervals_checked=intervals_checked,
                    max_depth_reached=max_depth_reached,
                )
            last_valid_t_sec = float(t_olds[seg_idx] + hs[seg_idx])

    b_r_all = _dop853_segments_to_bernstein7_batch(y_olds, f_mats)
    r_horner_chk = _eval_dop853_horner_batch(y_olds, f_mats, _BERN_EVAL_X)
    r_bern_chk = b_r_all @ _BERN_EVAL_MAT_7
    t_mid_all = t_olds + 0.5 * hs
    y_mid_direct = np.asarray(sol(t_mid_all), dtype=np.float64)
    if y_mid_direct.ndim == 1:
        y_mid_direct = y_mid_direct[:, None]
    if not np.isfinite(b_r_all).all() or not np.isfinite(r_horner_chk).all() or not np.isfinite(y_mid_direct[:3, :]).all():
        return ContinuousDomainValidationResult(
            status=ContinuousDomainStatus.UNRESOLVED,
            last_valid_t_sec=last_valid_t_sec,
            violating_interval_t_sec=(last_valid_t_sec, float(t_nodes[-1])),
            termination_t_sec=last_valid_t_sec,
            termination_time_uncertainty_sec=abs(float(t_nodes[-1]) - last_valid_t_sec),
            reason="Non-finite Bernstein polynomial or dense-output evaluation.",
            intervals_checked=0,
            max_depth_reached=0,
        )

    conv_errs_horner = np.max(np.linalg.norm(r_bern_chk - r_horner_chk, axis=1), axis=1)
    conv_errs_mid = np.linalg.norm(r_bern_chk[:, :, 4] - y_mid_direct[:3, :].T, axis=1)
    conv_errs = np.maximum(conv_errs_horner, conv_errs_mid)
    r_scales = np.maximum(np.max(np.abs(b_r_all), axis=(1, 2)), 1.0)
    bad_conv = np.where((~np.isfinite(conv_errs)) | (conv_errs > np.maximum(1e-6, 1e-9 * r_scales)))[0]

    b_z_all = np.einsum("k,nkm->nm", k_gcrs, b_r_all)
    a_all = np.concatenate((b_r_all, b_z_all[:, None, :]), axis=1)
    a_sq_all = np.einsum("mij,nki,nkj->nkm", _BERN_PROD_7_14, a_all, a_all)
    b_r_sq_all = a_sq_all[:, 0, :] + a_sq_all[:, 1, :] + a_sq_all[:, 2, :]
    b_z_sq_all = a_sq_all[:, 3, :]
    b_g_e_all = (b_r_sq_all - b_z_sq_all) / re_sq + b_z_sq_all / rb_sq - 1.0
    b_g_min_all = b_r_sq_all - r_min_sq
    b_g_max_all = r_max_sq - b_r_sq_all

    eps_r_min_all = 2.0 * r_scales * conv_errs + conv_errs * conv_errs + 64.0 * eps_mach * (r_scales * r_scales + r_min_sq)
    eps_r_max_all = 2.0 * r_scales * conv_errs + conv_errs * conv_errs + 64.0 * eps_mach * (r_scales * r_scales + r_max_sq)
    eps_e_all = (2.0 * r_scales * conv_errs + conv_errs * conv_errs) / rb_sq + 64.0 * eps_mach * ((r_scales * r_scales) / rb_sq + 1.0)

    seg_fast_valid = (
        (np.min(b_g_e_all, axis=1) > eps_e_all)
        & (np.min(b_g_min_all, axis=1) > eps_r_min_all)
        & (np.min(b_g_max_all, axis=1) > eps_r_max_all)
        & np.isfinite(b_g_e_all).all(axis=1)
        & np.isfinite(b_g_min_all).all(axis=1)
        & np.isfinite(b_g_max_all).all(axis=1)
    )
    if bad_conv.size > 0:
        seg_fast_valid[bad_conv] = False

    for seg_idx in range(n_seg):
        t_old_f = float(t_olds[seg_idx])
        h_f = float(hs[seg_idx])

        if bad_conv.size > 0 and seg_idx == int(bad_conv[0]):
            t_end_seg = t_old_f + h_f
            return ContinuousDomainValidationResult(
                status=ContinuousDomainStatus.UNRESOLVED,
                last_valid_t_sec=last_valid_t_sec,
                violating_interval_t_sec=(last_valid_t_sec, t_end_seg),
                termination_t_sec=last_valid_t_sec,
                termination_time_uncertainty_sec=abs(t_end_seg - last_valid_t_sec),
                reason=f"Dense-output Bernstein conversion discrepancy ({float(conv_errs[seg_idx]):.3e} km) exceeded tolerance.",
                intervals_checked=intervals_checked,
                max_depth_reached=max_depth_reached,
            )

        if seg_fast_valid[seg_idx]:
            if intervals_checked >= eff_max_intervals:
                t_end_seg = t_old_f + h_f
                return ContinuousDomainValidationResult(
                    status=ContinuousDomainStatus.UNRESOLVED,
                    last_valid_t_sec=last_valid_t_sec,
                    violating_interval_t_sec=(t_old_f, t_end_seg),
                    termination_t_sec=last_valid_t_sec,
                    termination_time_uncertainty_sec=abs(t_end_seg - last_valid_t_sec),
                    reason="Continuous domain validation budget exhausted before interval validity was established.",
                    intervals_checked=intervals_checked,
                    max_depth_reached=max_depth_reached,
                )
            intervals_checked += 1
            last_valid_t_sec = t_old_f + h_f
            continue

        b_stack = np.vstack((b_g_e_all[seg_idx], b_g_min_all[seg_idx], b_g_max_all[seg_idx]))
        r_scale = float(r_scales[seg_idx])
        eps_r_min_base = float(eps_r_min_all[seg_idx])
        eps_r_max_base = float(eps_r_max_all[seg_idx])
        eps_e_base = float(eps_e_all[seg_idx])

        stack = [(0.0, 1.0, b_stack, 0)]
        while stack:
            u, v, b_cur, depth = stack.pop()
            t_u = t_old_f + u * h_f
            t_v = t_old_f + v * h_f

            if intervals_checked >= eff_max_intervals or (time.monotonic() - t_wall0) > eff_timeout:
                return ContinuousDomainValidationResult(
                    status=ContinuousDomainStatus.UNRESOLVED,
                    last_valid_t_sec=last_valid_t_sec,
                    violating_interval_t_sec=(t_u, t_v),
                    termination_t_sec=last_valid_t_sec,
                    termination_time_uncertainty_sec=abs(t_v - last_valid_t_sec),
                    reason="Continuous domain validation budget exhausted before interval validity was established.",
                    intervals_checked=intervals_checked,
                    max_depth_reached=max_depth_reached,
                )

            intervals_checked += 1
            if depth > max_depth_reached:
                max_depth_reached = depth

            if not np.isfinite(b_cur).all():
                return ContinuousDomainValidationResult(
                    status=ContinuousDomainStatus.UNRESOLVED,
                    last_valid_t_sec=last_valid_t_sec,
                    violating_interval_t_sec=(t_u, t_v),
                    termination_t_sec=last_valid_t_sec,
                    termination_time_uncertainty_sec=abs(t_v - last_valid_t_sec),
                    reason="Non-finite Bernstein constraint coefficients.",
                    intervals_checked=intervals_checked,
                    max_depth_reached=max_depth_reached,
                )

            eps_e = eps_e_base + 32.0 * (depth + 1) * eps_mach * ((r_scale * r_scale) / rb_sq + 1.0)
            eps_r_min = eps_r_min_base + 32.0 * (depth + 1) * eps_mach * (r_scale * r_scale + r_min_sq)
            eps_r_max = eps_r_max_base + 32.0 * (depth + 1) * eps_mach * (r_scale * r_scale + r_max_sq)

            b_e = b_cur[0]
            b_min = b_cur[1]
            b_max = b_cur[2]

            if float(np.min(b_e)) > eps_e and float(np.min(b_min)) > eps_r_min and float(np.min(b_max)) > eps_r_max:
                last_valid_t_sec = t_v
                continue

            if float(np.max(b_e)) < -eps_e:
                return ContinuousDomainValidationResult(
                    status=ContinuousDomainStatus.EARTH_INTERSECTION,
                    last_valid_t_sec=last_valid_t_sec,
                    violating_interval_t_sec=(t_u, t_v),
                    termination_t_sec=last_valid_t_sec,
                    termination_time_uncertainty_sec=abs(t_v - last_valid_t_sec),
                    reason="Trajectory intersected WGS84 Earth surface.",
                    intervals_checked=intervals_checked,
                    max_depth_reached=max_depth_reached,
                )

            if float(np.max(b_min)) < -eps_r_min or float(np.max(b_max)) < -eps_r_max:
                return ContinuousDomainValidationResult(
                    status=ContinuousDomainStatus.RADIUS_OUT_OF_DOMAIN,
                    last_valid_t_sec=last_valid_t_sec,
                    violating_interval_t_sec=(t_u, t_v),
                    termination_t_sec=last_valid_t_sec,
                    termination_time_uncertainty_sec=abs(t_v - last_valid_t_sec),
                    reason=f"Trajectory crossed supported radius domain [{min_radius_km:.3f}, {max_radius_km:.3f}] km.",
                    intervals_checked=intervals_checked,
                    max_depth_reached=max_depth_reached,
                )

            if depth >= eff_max_depth:
                if depth >= 12:
                    if float(b_e[-1]) < -eps_e:
                        return ContinuousDomainValidationResult(
                            status=ContinuousDomainStatus.EARTH_INTERSECTION,
                            last_valid_t_sec=last_valid_t_sec,
                            violating_interval_t_sec=(t_u, t_v),
                            termination_t_sec=last_valid_t_sec,
                            termination_time_uncertainty_sec=abs(t_v - last_valid_t_sec),
                            reason="Trajectory intersected WGS84 Earth surface.",
                            intervals_checked=intervals_checked,
                            max_depth_reached=max_depth_reached,
                        )
                    if float(b_min[-1]) < -eps_r_min or float(b_max[-1]) < -eps_r_max:
                        return ContinuousDomainValidationResult(
                            status=ContinuousDomainStatus.RADIUS_OUT_OF_DOMAIN,
                            last_valid_t_sec=last_valid_t_sec,
                            violating_interval_t_sec=(t_u, t_v),
                            termination_t_sec=last_valid_t_sec,
                            termination_time_uncertainty_sec=abs(t_v - last_valid_t_sec),
                            reason=f"Trajectory crossed supported radius domain [{min_radius_km:.3f}, {max_radius_km:.3f}] km.",
                            intervals_checked=intervals_checked,
                            max_depth_reached=max_depth_reached,
                        )
                return ContinuousDomainValidationResult(
                    status=ContinuousDomainStatus.UNRESOLVED,
                    last_valid_t_sec=last_valid_t_sec,
                    violating_interval_t_sec=(t_u, t_v),
                    termination_t_sec=last_valid_t_sec,
                    termination_time_uncertainty_sec=abs(t_v - last_valid_t_sec),
                    reason="Near-boundary orbital domain interval could not be resolved within subdivision depth budget.",
                    intervals_checked=intervals_checked,
                    max_depth_reached=max_depth_reached,
                )

            b_left, b_right = _de_casteljau_split_batch(b_cur)
            mid = 0.5 * (u + v)
            stack.append((mid, v, b_right, depth + 1))
            stack.append((u, mid, b_left, depth + 1))

    return ContinuousDomainValidationResult(
        status=ContinuousDomainStatus.VALID,
        last_valid_t_sec=last_valid_t_sec,
        violating_interval_t_sec=None,
        termination_t_sec=None,
        termination_time_uncertainty_sec=None,
        reason=None,
        intervals_checked=intervals_checked,
        max_depth_reached=max_depth_reached,
    )


def integrate_orbit_dop853(
    start_utc: datetime,
    initial_r_km: np.ndarray,
    initial_v_km_s: np.ndarray,
    duration_seconds: float,
    dynamics_model: DynamicsModelType,
    k_gcrs: np.ndarray,
    rtol: Optional[float] = None,
    atol_pos_km: Optional[float] = None,
    atol_vel_km_s: Optional[float] = None,
    max_step_seconds: Optional[float] = None,
    max_evaluations: Optional[int] = None,
    min_radius_km: Optional[float] = None,
    max_radius_km: Optional[float] = None,
    max_steps: Optional[int] = None,
    domain_max_depth: Optional[int] = None,
    domain_max_intervals: Optional[int] = None,
    domain_timeout_seconds: Optional[float] = None,
    max_batch_samples: Optional[int] = None,
    initial_reserved_steps: Optional[int] = None,
    reserve_step_chunk_fn: Optional[Callable[[int], None]] = None,
    reserve_domain_work_fn: Optional[Callable[[int], None]] = None,
) -> IntegratedOrbitSolution:
    t0_utc = normalize_utc_timestamp(start_utc)
    if not math.isfinite(duration_seconds) or abs(duration_seconds) <= 0.0:
        raise InvalidParametersError("duration_seconds must be finite and non-zero.")
    k_unit = validate_earth_axis(k_gcrs)
    r_min = config.MANEUVER_MIN_SUPPORTED_RADIUS_KM if min_radius_km is None else float(min_radius_km)
    r_max = config.MANEUVER_MAX_SUPPORTED_RADIUS_KM if max_radius_km is None else float(max_radius_km)
    validate_orbital_state(initial_r_km, initial_v_km_s, k_unit, min_radius_km=r_min, max_radius_km=r_max)

    eff_rtol = config.MANEUVER_SOLVER_RTOL if rtol is None else float(rtol)
    eff_atol_pos = config.MANEUVER_SOLVER_ATOL_POS_KM if atol_pos_km is None else float(atol_pos_km)
    eff_atol_vel = config.MANEUVER_SOLVER_ATOL_VEL_KM_S if atol_vel_km_s is None else float(atol_vel_km_s)
    eff_max_step = config.MANEUVER_SOLVER_MAX_STEP_SECONDS if max_step_seconds is None else float(max_step_seconds)
    eff_max_evals = config.MANEUVER_MAX_SOLVER_EVALS if max_evaluations is None else int(max_evaluations)
    eff_max_steps = config.MANEUVER_MAX_INTEGRATION_STEPS if max_steps is None else int(max_steps)
    eff_batch_lim = config.MANEUVER_MAX_BATCH_EVAL_SAMPLES if max_batch_samples is None else int(max_batch_samples)
    _validate_solver_params(eff_rtol, eff_atol_pos, eff_atol_vel, eff_max_step, eff_max_evals)

    y0 = np.concatenate((initial_r_km, initial_v_km_s)).astype(np.float64)
    atol_vec = np.array(
        [eff_atol_pos, eff_atol_pos, eff_atol_pos, eff_atol_vel, eff_atol_vel, eff_atol_vel],
        dtype=np.float64,
    )

    eval_counter = [0]
    step_counter = [0]
    reserved_steps = [initial_reserved_steps if initial_reserved_steps is not None else eff_max_steps]
    last_step_abs_t = [0.0]
    include_j2 = dynamics_model == DynamicsModelType.CENTRAL_PLUS_J2

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        eval_counter[0] += 1
        if eval_counter[0] > eff_max_evals:
            raise _EvaluationBudgetExceeded("Solver evaluation budget exceeded.")
        if not np.isfinite(y).all():
            raise _NonFiniteStateError("Non-finite solver state encountered.")
        r = y[:3]
        v = y[3:]
        rho_sq = float(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
        if rho_sq <= 1.0:
            raise _NonFiniteStateError("Orbital radius collapsed below 1 km.")
        rho = math.sqrt(rho_sq)
        acc = -(MU_EARTH_KM3_S2 / (rho_sq * rho)) * r
        if include_j2:
            z = float(r[0] * k_unit[0] + r[1] * k_unit[1] + r[2] * k_unit[2])
            z_ratio_sq = (z * z) / rho_sq
            coeff = (1.5 * J2_EARTH * MU_EARTH_KM3_S2 * RE_EARTH_KM * RE_EARTH_KM) / (rho_sq * rho_sq * rho)
            acc = acc + coeff * ((5.0 * z_ratio_sq - 1.0) * r - 2.0 * z * k_unit)
        return np.concatenate((v, acc))

    def earth_impact_event(_t: float, y: np.ndarray) -> float:
        return wgs84_surface_margin(y[:3], k_unit)

    setattr(earth_impact_event, "terminal", True)
    setattr(earth_impact_event, "direction", -1)

    def min_radius_event(_t: float, y: np.ndarray) -> float:
        r = y[:3]
        return math.sqrt(float(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])) - r_min

    setattr(min_radius_event, "terminal", True)
    setattr(min_radius_event, "direction", -1)

    def max_radius_event(_t: float, y: np.ndarray) -> float:
        r = y[:3]
        return r_max - math.sqrt(float(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]))

    setattr(max_radius_event, "terminal", True)
    setattr(max_radius_event, "direction", -1)

    def step_budget_event(t: float, _y: np.ndarray) -> float:
        abs_t = abs(float(t))
        if abs_t > last_step_abs_t[0]:
            last_step_abs_t[0] = abs_t
            step_counter[0] += 1
            if step_counter[0] > eff_max_steps:
                raise _StepBudgetExceeded(f"Accepted integration step budget ({eff_max_steps}) exceeded.")
            if reserve_step_chunk_fn is not None and step_counter[0] > reserved_steps[0]:
                chunk = min(512, max(1, eff_max_steps - reserved_steps[0]))
                try:
                    reserve_step_chunk_fn(chunk)
                except Exception as exc:
                    raise _MemoryBudgetExceeded(str(exc)) from exc
                reserved_steps[0] += chunk
        return 1.0

    setattr(step_budget_event, "terminal", False)

    try:
        res = solve_ivp(
            rhs,
            (0.0, float(duration_seconds)),
            y0,
            method="DOP853",
            rtol=eff_rtol,
            atol=atol_vec,
            max_step=eff_max_step,
            dense_output=True,
            events=[earth_impact_event, min_radius_event, max_radius_event, step_budget_event],
        )
    except _MemoryBudgetExceeded:
        raise
    except (_EvaluationBudgetExceeded, _StepBudgetExceeded) as exc:
        return IntegratedOrbitSolution(
            start_utc=t0_utc,
            duration_seconds=duration_seconds,
            sol=None,
            status=IntegrationStatus.EVALUATION_BUDGET_EXCEEDED,
            domain_status=ContinuousDomainStatus.NOT_EVALUATED,
            termination_time_utc=None,
            termination_reason=str(exc),
            solver_evals=eval_counter[0],
            initial_y=y0,
            final_y=None,
            final_t_sec=0.0,
            step_count=step_counter[0],
            validated_interval_end_seconds=0.0,
            max_batch_samples=eff_batch_lim,
        )
    except _NonFiniteStateError as exc:
        return IntegratedOrbitSolution(
            start_utc=t0_utc,
            duration_seconds=duration_seconds,
            sol=None,
            status=IntegrationStatus.FAILED,
            domain_status=ContinuousDomainStatus.NOT_EVALUATED,
            termination_time_utc=None,
            termination_reason=str(exc),
            solver_evals=eval_counter[0],
            initial_y=y0,
            final_y=None,
            final_t_sec=0.0,
            step_count=step_counter[0],
            validated_interval_end_seconds=0.0,
            max_batch_samples=eff_batch_lim,
        )

    has_earth_ev = bool(res.t_events and len(res.t_events[0]) > 0)
    has_rmin_ev = bool(res.t_events and len(res.t_events[1]) > 0)
    has_rmax_ev = bool(res.t_events and len(res.t_events[2]) > 0)

    if res.sol is not None and res.t.size >= 2:
        n_segs = max(1, len(res.t) - 1)
        if reserve_domain_work_fn is not None:
            reserve_domain_work_fn(n_segs)
        dom = _validate_continuous_domain(
            res.sol,
            res.t,
            k_unit,
            r_min,
            r_max,
            max_depth=domain_max_depth,
            max_intervals=domain_max_intervals,
            timeout_seconds=domain_timeout_seconds,
        )
        if dom.status == ContinuousDomainStatus.EARTH_INTERSECTION:
            term_t = dom.termination_t_sec if dom.termination_t_sec is not None else dom.last_valid_t_sec
            return IntegratedOrbitSolution(
                start_utc=t0_utc,
                duration_seconds=duration_seconds,
                sol=None,
                status=IntegrationStatus.EARTH_INTERSECTION_TERMINATED,
                domain_status=dom.status,
                termination_time_utc=t0_utc + timedelta(seconds=term_t),
                termination_reason=dom.reason,
                solver_evals=eval_counter[0],
                initial_y=y0,
                final_y=None,
                final_t_sec=term_t,
                step_count=len(res.t),
                validated_interval_end_seconds=dom.last_valid_t_sec,
                termination_time_uncertainty_sec=dom.termination_time_uncertainty_sec,
                violating_interval_t_sec=dom.violating_interval_t_sec,
                max_batch_samples=eff_batch_lim,
            )
        if dom.status == ContinuousDomainStatus.RADIUS_OUT_OF_DOMAIN:
            term_t = dom.termination_t_sec if dom.termination_t_sec is not None else dom.last_valid_t_sec
            return IntegratedOrbitSolution(
                start_utc=t0_utc,
                duration_seconds=duration_seconds,
                sol=None,
                status=IntegrationStatus.UNSUPPORTED_REGIME_TERMINATED,
                domain_status=dom.status,
                termination_time_utc=t0_utc + timedelta(seconds=term_t),
                termination_reason=dom.reason,
                solver_evals=eval_counter[0],
                initial_y=y0,
                final_y=None,
                final_t_sec=term_t,
                step_count=len(res.t),
                validated_interval_end_seconds=dom.last_valid_t_sec,
                termination_time_uncertainty_sec=dom.termination_time_uncertainty_sec,
                violating_interval_t_sec=dom.violating_interval_t_sec,
                max_batch_samples=eff_batch_lim,
            )
        if dom.status == ContinuousDomainStatus.UNRESOLVED:
            at_terminal_event = False
            if dom.violating_interval_t_sec is not None:
                t_hi_v = dom.violating_interval_t_sec[1]
                for ev_list_idx in (0, 1, 2):
                    if res.t_events and len(res.t_events[ev_list_idx]) > 0:
                        if abs(t_hi_v - float(res.t_events[ev_list_idx][0])) <= 1e-3:
                            at_terminal_event = True
                            break
            if not at_terminal_event:
                term_t = dom.termination_t_sec if dom.termination_t_sec is not None else dom.last_valid_t_sec
                return IntegratedOrbitSolution(
                    start_utc=t0_utc,
                    duration_seconds=duration_seconds,
                    sol=None,
                    status=IntegrationStatus.DOMAIN_UNRESOLVED,
                    domain_status=dom.status,
                    termination_time_utc=t0_utc + timedelta(seconds=term_t),
                    termination_reason=dom.reason,
                    solver_evals=eval_counter[0],
                    initial_y=y0,
                    final_y=None,
                    final_t_sec=term_t,
                    step_count=len(res.t),
                    validated_interval_end_seconds=dom.last_valid_t_sec,
                    termination_time_uncertainty_sec=dom.termination_time_uncertainty_sec,
                    violating_interval_t_sec=dom.violating_interval_t_sec,
                    max_batch_samples=eff_batch_lim,
                )

    if has_earth_ev:
        t_hit = float(res.t_events[0][0])
        return IntegratedOrbitSolution(
            start_utc=t0_utc,
            duration_seconds=duration_seconds,
            sol=None,
            status=IntegrationStatus.EARTH_INTERSECTION_TERMINATED,
            domain_status=ContinuousDomainStatus.EARTH_INTERSECTION,
            termination_time_utc=t0_utc + timedelta(seconds=t_hit),
            termination_reason="Trajectory intersected WGS84 Earth surface.",
            solver_evals=eval_counter[0],
            initial_y=y0,
            final_y=res.y[:, -1] if res.y.size else None,
            final_t_sec=t_hit,
            step_count=len(res.t),
            validated_interval_end_seconds=t_hit,
            max_batch_samples=eff_batch_lim,
        )

    if has_rmin_ev:
        t_min_hit = float(res.t_events[1][0])
        return IntegratedOrbitSolution(
            start_utc=t0_utc,
            duration_seconds=duration_seconds,
            sol=None,
            status=IntegrationStatus.UNSUPPORTED_REGIME_TERMINATED,
            domain_status=ContinuousDomainStatus.RADIUS_OUT_OF_DOMAIN,
            termination_time_utc=t0_utc + timedelta(seconds=t_min_hit),
            termination_reason=f"Trajectory crossed below minimum supported radius ({r_min:.1f} km).",
            solver_evals=eval_counter[0],
            initial_y=y0,
            final_y=res.y[:, -1] if res.y.size else None,
            final_t_sec=t_min_hit,
            step_count=len(res.t),
            validated_interval_end_seconds=t_min_hit,
            max_batch_samples=eff_batch_lim,
        )

    if has_rmax_ev:
        t_esc = float(res.t_events[2][0])
        return IntegratedOrbitSolution(
            start_utc=t0_utc,
            duration_seconds=duration_seconds,
            sol=None,
            status=IntegrationStatus.UNSUPPORTED_REGIME_TERMINATED,
            domain_status=ContinuousDomainStatus.RADIUS_OUT_OF_DOMAIN,
            termination_time_utc=t0_utc + timedelta(seconds=t_esc),
            termination_reason=f"Trajectory exceeded maximum supported radius ({r_max:.1f} km).",
            solver_evals=eval_counter[0],
            initial_y=y0,
            final_y=res.y[:, -1] if res.y.size else None,
            final_t_sec=t_esc,
            step_count=len(res.t),
            validated_interval_end_seconds=t_esc,
            max_batch_samples=eff_batch_lim,
        )

    if not res.success or res.sol is None or res.y.size == 0 or not np.isfinite(res.y).all():
        return IntegratedOrbitSolution(
            start_utc=t0_utc,
            duration_seconds=duration_seconds,
            sol=None,
            status=IntegrationStatus.FAILED,
            domain_status=ContinuousDomainStatus.NOT_EVALUATED,
            termination_time_utc=None,
            termination_reason=getattr(res, "message", "DOP853 integration failed."),
            solver_evals=eval_counter[0],
            initial_y=y0,
            final_y=None,
            final_t_sec=0.0,
            validated_interval_end_seconds=0.0,
            max_batch_samples=eff_batch_lim,
        )

    final_t = float(res.t[-1])
    return IntegratedOrbitSolution(
        start_utc=t0_utc,
        duration_seconds=duration_seconds,
        sol=res.sol,
        status=IntegrationStatus.COMPLETED,
        domain_status=ContinuousDomainStatus.VALID,
        termination_time_utc=None,
        termination_reason=None,
        solver_evals=eval_counter[0],
        initial_y=y0,
        final_y=res.y[:, -1],
        final_t_sec=final_t,
        step_count=len(res.t),
        validated_interval_end_seconds=final_t,
        max_batch_samples=eff_batch_lim,
    )


def integrate_orbit_time_varying_k(
    start_utc: datetime,
    initial_r_km: np.ndarray,
    initial_v_km_s: np.ndarray,
    duration_seconds: float,
    rtol: float = 1e-10,
    atol_pos_km: float = 1e-9,
    atol_vel_km_s: float = 1e-12,
    max_step_seconds: float = 30.0,
) -> IntegratedOrbitSolution:
    t0_utc = normalize_utc_timestamp(start_utc)
    n_knots = max(5, int(abs(duration_seconds) // 3600.0) + 2)
    t_knots = np.linspace(0.0, float(duration_seconds), n_knots)
    if duration_seconds < 0.0:
        t_knots_asc = t_knots[::-1]
        k_knots_asc = np.array(
            [compute_earth_symmetry_axis_gcrs(t0_utc + timedelta(seconds=float(ts))) for ts in t_knots_asc],
            dtype=np.float64,
        )
        k_spline = CubicSpline(t_knots_asc, k_knots_asc, axis=0)
    else:
        k_knots = np.array(
            [compute_earth_symmetry_axis_gcrs(t0_utc + timedelta(seconds=float(ts))) for ts in t_knots],
            dtype=np.float64,
        )
        k_spline = CubicSpline(t_knots, k_knots, axis=0)
    y0 = np.concatenate((initial_r_km, initial_v_km_s)).astype(np.float64)
    atol_vec = np.array([atol_pos_km] * 3 + [atol_vel_km_s] * 3, dtype=np.float64)
    eval_counter = [0]

    def rhs(t_sec: float, y: np.ndarray) -> np.ndarray:
        eval_counter[0] += 1
        k_t = np.asarray(k_spline(t_sec), dtype=np.float64)
        k_t = k_t / float(np.linalg.norm(k_t))
        r = y[:3]
        v = y[3:]
        acc = acceleration_central_gravity(r) + acceleration_j2(r, k_t)
        return np.concatenate((v, acc))

    res = solve_ivp(
        rhs,
        (0.0, float(duration_seconds)),
        y0,
        method="DOP853",
        rtol=rtol,
        atol=atol_vec,
        max_step=max_step_seconds,
        dense_output=True,
    )
    final_t = float(res.t[-1]) if res.t.size else 0.0
    return IntegratedOrbitSolution(
        start_utc=t0_utc,
        duration_seconds=duration_seconds,
        sol=res.sol,
        status=IntegrationStatus.COMPLETED if res.success else IntegrationStatus.FAILED,
        domain_status=ContinuousDomainStatus.VALID if res.success else ContinuousDomainStatus.NOT_EVALUATED,
        termination_time_utc=None,
        termination_reason=None,
        solver_evals=eval_counter[0],
        initial_y=y0,
        final_y=res.y[:, -1] if res.y.size else None,
        final_t_sec=final_t,
        step_count=len(res.t),
        validated_interval_end_seconds=final_t if res.success else 0.0,
    )


def compute_solution_diagnostics(
    sol: IntegratedOrbitSolution,
    dynamics_model: DynamicsModelType,
    k_gcrs: np.ndarray,
) -> Tuple[bool, float, float, float]:
    if sol.status != IntegrationStatus.COMPLETED or sol._sol is None:
        return False, float("nan"), float("nan"), float("nan")
    t_samples = np.linspace(0.0, sol.final_t_sec, 25)
    pos, vel = sol.evaluate_elapsed(t_samples)
    if not (np.isfinite(pos).all() and np.isfinite(vel).all()):
        return False, float("nan"), float("nan"), float("nan")

    e0 = specific_mechanical_energy(pos[0], vel[0], dynamics_model, k_gcrs)
    h0 = np.cross(pos[0], vel[0])
    h0_norm = float(np.linalg.norm(h0))
    hk0 = float(np.dot(h0, k_gcrs))

    max_e_drift = 0.0
    max_h_drift = 0.0
    for idx in range(len(t_samples)):
        ei = specific_mechanical_energy(pos[idx], vel[idx], dynamics_model, k_gcrs)
        max_e_drift = max(max_e_drift, abs(ei - e0) / max(abs(e0), 1e-12))
        hi = np.cross(pos[idx], vel[idx])
        if dynamics_model == DynamicsModelType.CENTRAL_GRAVITY_ONLY:
            max_h_drift = max(max_h_drift, float(np.linalg.norm(hi - h0)) / max(h0_norm, 1e-12))
        else:
            hki = float(np.dot(hi, k_gcrs))
            max_h_drift = max(max_h_drift, abs(hki - hk0) / max(h0_norm, 1e-12))

    t_mid = 0.5 * sol.final_t_sec
    h_fd = min(1e-3, 0.1 * abs(sol.final_t_sec))
    p_plus, _ = sol.evaluate_elapsed(t_mid + h_fd)
    p_minus, _ = sol.evaluate_elapsed(t_mid - h_fd)
    _, v_mid = sol.evaluate_elapsed(t_mid)
    v_fd = (p_plus - p_minus) / (2.0 * h_fd)
    deriv_err = float(np.linalg.norm(v_fd - v_mid))

    passed = (max_e_drift <= 1e-8) and (max_h_drift <= 1e-8) and (deriv_err <= 1e-6)
    return passed, max_e_drift, max_h_drift, deriv_err
