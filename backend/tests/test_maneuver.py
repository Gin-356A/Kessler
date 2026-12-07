import gc
import json
import math
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.integrate import solve_ivp
from scipy.integrate._ivp.common import OdeSolution
from scipy.integrate._ivp.rk import Dop853DenseOutput

from app import config
from app.models.collision import ConjunctionEvent, ConjunctionObjectState, ScreeningCompleteness, ScreeningMode
from app.models.maneuver import (
    ContinuousDomainStatus,
    DynamicsModelType,
    IntegrationStatus,
    ManeuverCapabilityStatus,
    ManeuverDeltaVInput,
    SimulationSuitabilityStatus,
)
from app.models.orbit import CartesianPosition, CartesianVelocity
from app.models.satellite import DataFreshness, SatelliteCategory
from app.services import collision_service, maneuver_dynamics, maneuver_service, satellite_service
from app.services.orbit_service import InvalidParametersError, PropagationFailedError
from tests.test_satellites import DEBRIS_CSV, SAMPLE_CSV, STARLINK_CSV

BASE_TIME = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)


def _mock_fetch_all(url: str) -> str:
    if "CATNR=25544" in url:
        return SAMPLE_CSV
    if "GROUP=starlink" in url:
        return STARLINK_CSV
    if "GROUP=cosmos-2251-debris" in url or "NAME=COSMOS" in url:
        return DEBRIS_CSV
    return ""


@pytest.fixture(autouse=True)
def _isolated_maneuver_env(tmp_path):
    with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(tmp_path / "maneuver_test.db")):
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        collision_service.ensure_collision_executor()
        maneuver_service.clear_maneuver_cache()
        maneuver_service.reset_concurrency_stats()
        yield
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        collision_service.ensure_collision_executor()
        maneuver_service.clear_maneuver_cache()
        maneuver_service.reset_concurrency_stats()


def _solve_kepler_state(
    a_km: float,
    ecc: float,
    inc_rad: float,
    raan_rad: float,
    argp_rad: float,
    t_sec: float,
    mu: float = maneuver_dynamics.MU_EARTH_KM3_S2,
) -> tuple[np.ndarray, np.ndarray]:
    n = math.sqrt(mu / (a_km ** 3))
    m_anom = n * t_sec
    e_anom = m_anom
    for _ in range(30):
        f_val = e_anom - ecc * math.sin(e_anom) - m_anom
        fp_val = 1.0 - ecc * math.cos(e_anom)
        delta = f_val / fp_val
        e_anom -= delta
        if abs(delta) < 1e-14:
            break

    cos_e = math.cos(e_anom)
    sin_e = math.sin(e_anom)
    sqrt_1me2 = math.sqrt(1.0 - ecc * ecc)
    r_orb = np.array([a_km * (cos_e - ecc), a_km * sqrt_1me2 * sin_e, 0.0], dtype=np.float64)
    edot = n / (1.0 - ecc * cos_e)
    v_orb = np.array([-a_km * sin_e * edot, a_km * sqrt_1me2 * cos_e * edot, 0.0], dtype=np.float64)

    c_o, s_o = math.cos(raan_rad), math.sin(raan_rad)
    c_i, s_i = math.cos(inc_rad), math.sin(inc_rad)
    c_w, s_w = math.cos(argp_rad), math.sin(argp_rad)

    rot = np.array([
        [c_o * c_w - s_o * s_w * c_i, -c_o * s_w - s_o * c_w * c_i, s_o * s_i],
        [s_o * c_w + c_o * s_w * c_i, -s_o * s_w + c_o * c_w * c_i, -c_o * s_i],
        [s_w * s_i, c_w * s_i, c_i],
    ], dtype=np.float64)
    return rot @ r_orb, rot @ v_orb


class TestCentralGravityAnalyticalValidation:
    def test_circular_orbit_analytical_and_period_conservation(self):
        r0_mag = 7000.0
        v0_mag = math.sqrt(maneuver_dynamics.MU_EARTH_KM3_S2 / r0_mag)
        period = 2.0 * math.pi * math.sqrt((r0_mag ** 3) / maneuver_dynamics.MU_EARTH_KM3_S2)
        r0 = np.array([r0_mag, 0.0, 0.0], dtype=np.float64)
        v0 = np.array([0.0, v0_mag, 0.0], dtype=np.float64)
        k_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        sol = maneuver_dynamics.integrate_orbit_dop853(
            start_utc=BASE_TIME,
            initial_r_km=r0,
            initial_v_km_s=v0,
            duration_seconds=3.0 * period,
            dynamics_model=DynamicsModelType.CENTRAL_GRAVITY_ONLY,
            k_gcrs=k_axis,
        )
        assert sol.status == IntegrationStatus.COMPLETED

        t_grid = np.linspace(0.0, 3.0 * period, 100)
        pos_num, vel_num = sol.evaluate_elapsed(t_grid)
        n_rate = math.sqrt(maneuver_dynamics.MU_EARTH_KM3_S2 / (r0_mag ** 3))
        max_pos_err_m = 0.0
        max_vel_err_mm_s = 0.0
        for idx, t in enumerate(t_grid):
            ang = n_rate * t
            r_ref = np.array([r0_mag * math.cos(ang), r0_mag * math.sin(ang), 0.0])
            v_ref = np.array([-v0_mag * math.sin(ang), v0_mag * math.cos(ang), 0.0])
            max_pos_err_m = max(max_pos_err_m, float(np.linalg.norm(pos_num[idx] - r_ref)) * 1000.0)
            max_vel_err_mm_s = max(max_vel_err_mm_s, float(np.linalg.norm(vel_num[idx] - v_ref)) * 1e6)

        assert max_pos_err_m <= 1.0
        assert max_vel_err_mm_s <= 1.0

    def test_eccentric_keplerian_energy_momentum_and_round_trip(self):
        a_km = 8200.0
        ecc = 0.18
        inc = math.radians(51.6)
        raan = math.radians(40.0)
        argp = math.radians(25.0)
        r0, v0 = _solve_kepler_state(a_km, ecc, inc, raan, argp, 0.0)
        k_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dur = 21600.0

        sol = maneuver_dynamics.integrate_orbit_dop853(
            start_utc=BASE_TIME,
            initial_r_km=r0,
            initial_v_km_s=v0,
            duration_seconds=dur,
            dynamics_model=DynamicsModelType.CENTRAL_GRAVITY_ONLY,
            k_gcrs=k_axis,
        )
        assert sol.status == IntegrationStatus.COMPLETED

        t_samples = np.linspace(0.0, dur, 73)
        pos_num, vel_num = sol.evaluate_elapsed(t_samples)
        e0 = maneuver_dynamics.specific_mechanical_energy(r0, v0, DynamicsModelType.CENTRAL_GRAVITY_ONLY, k_axis)
        h0 = np.cross(r0, v0)

        max_pos_err_m = 0.0
        max_vel_err_mm_s = 0.0
        for idx, t in enumerate(t_samples):
            r_ref, v_ref = _solve_kepler_state(a_km, ecc, inc, raan, argp, float(t))
            max_pos_err_m = max(max_pos_err_m, float(np.linalg.norm(pos_num[idx] - r_ref)) * 1000.0)
            max_vel_err_mm_s = max(max_vel_err_mm_s, float(np.linalg.norm(vel_num[idx] - v_ref)) * 1e6)
            ei = maneuver_dynamics.specific_mechanical_energy(
                pos_num[idx], vel_num[idx], DynamicsModelType.CENTRAL_GRAVITY_ONLY, k_axis
            )
            hi = np.cross(pos_num[idx], vel_num[idx])
            assert abs(ei - e0) / abs(e0) < 1e-10
            assert float(np.linalg.norm(hi - h0)) / float(np.linalg.norm(h0)) < 1e-10

        assert max_pos_err_m <= 1.0
        assert max_vel_err_mm_s <= 1.0

        r_end, v_end = sol.evaluate_elapsed(dur)
        sol_back = maneuver_dynamics.integrate_orbit_dop853(
            start_utc=BASE_TIME + timedelta(seconds=dur),
            initial_r_km=r_end,
            initial_v_km_s=v_end,
            duration_seconds=-dur,
            dynamics_model=DynamicsModelType.CENTRAL_GRAVITY_ONLY,
            k_gcrs=k_axis,
        )
        r_rt, v_rt = sol_back.evaluate_elapsed(-dur)
        assert float(np.linalg.norm(r_rt - r0)) < 1e-6
        assert float(np.linalg.norm(v_rt - v0)) < 1e-9


class TestJ2PerturbationValidation:
    def test_j2_analytical_values_symmetry_rotation_and_conservation(self):
        k_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        rho = 7000.0
        mu = maneuver_dynamics.MU_EARTH_KM3_S2
        re = maneuver_dynamics.RE_EARTH_KM
        j2 = maneuver_dynamics.J2_EARTH

        r_eq = np.array([rho, 0.0, 0.0], dtype=np.float64)
        a_eq = maneuver_dynamics.acceleration_j2(r_eq, k_axis)
        expected_eq = -(1.5 * j2 * mu * re * re) / (rho ** 4)
        assert abs(a_eq[0] - expected_eq) < 1e-15
        assert abs(a_eq[1]) < 1e-15 and abs(a_eq[2]) < 1e-15

        r_pol = np.array([0.0, 0.0, rho], dtype=np.float64)
        a_pol = maneuver_dynamics.acceleration_j2(r_pol, k_axis)
        expected_pol = (3.0 * j2 * mu * re * re) / (rho ** 4)
        assert abs(a_pol[2] - expected_pol) < 1e-15
        assert abs(a_pol[2] / a_eq[0] + 2.0) < 1e-12

        r_neg_pol = -r_pol
        a_neg_pol = maneuver_dynamics.acceleration_j2(r_neg_pol, k_axis)
        assert np.allclose(a_neg_pol, -a_pol, atol=1e-15)

        theta = 0.37
        q_rot = np.array([
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta), -math.sin(theta)],
            [0.0, math.sin(theta), math.cos(theta)],
        ], dtype=np.float64)
        r_gen = np.array([5000.0, 3500.0, 3500.0], dtype=np.float64)
        a_1 = maneuver_dynamics.acceleration_j2(r_gen, k_axis)
        a_2 = maneuver_dynamics.acceleration_j2(q_rot @ r_gen, q_rot @ k_axis)
        assert np.allclose(a_2, q_rot @ a_1, atol=1e-14)

        k_gcrs = maneuver_dynamics.compute_earth_symmetry_axis_gcrs(BASE_TIME)
        assert abs(float(np.linalg.norm(k_gcrs)) - 1.0) < 1e-12

        r0, v0 = _solve_kepler_state(7100.0, 0.01, math.radians(53.0), 0.2, 0.4, 0.0)
        sol_j2 = maneuver_dynamics.integrate_orbit_dop853(
            start_utc=BASE_TIME,
            initial_r_km=r0,
            initial_v_km_s=v0,
            duration_seconds=86400.0,
            dynamics_model=DynamicsModelType.CENTRAL_PLUS_J2,
            k_gcrs=k_gcrs,
        )
        assert sol_j2.status == IntegrationStatus.COMPLETED

        e0 = maneuver_dynamics.specific_mechanical_energy(r0, v0, DynamicsModelType.CENTRAL_PLUS_J2, k_gcrs)
        hk0 = float(np.dot(np.cross(r0, v0), k_gcrs))
        h0 = np.cross(r0, v0)
        pos_s, vel_s = sol_j2.evaluate_elapsed(np.linspace(0.0, 86400.0, 25))
        for idx in range(len(pos_s)):
            ei = maneuver_dynamics.specific_mechanical_energy(
                pos_s[idx], vel_s[idx], DynamicsModelType.CENTRAL_PLUS_J2, k_gcrs
            )
            hi = np.cross(pos_s[idx], vel_s[idx])
            hki = float(np.dot(hi, k_gcrs))
            assert abs(ei - e0) / abs(e0) < 1e-10
            assert abs(hki - hk0) < 1e-9
        assert float(np.linalg.norm(np.cross(pos_s[-1], vel_s[-1]) - h0)) > 1e-2


class TestManeuverAndRTNValidation:
    def test_rtn_basis_conversions_and_instantaneous_energy_momentum(self):
        r0, v0 = _solve_kepler_state(7000.0, 0.01, math.radians(51.6), 0.5, 0.3, 0.0)
        r_hat, t_hat, n_hat = maneuver_dynamics.build_rtn_basis(r0, v0)
        assert abs(float(np.dot(r_hat, t_hat))) < 1e-14
        assert abs(float(np.dot(r_hat, n_hat))) < 1e-14
        assert abs(float(np.dot(t_hat, n_hat))) < 1e-14
        assert abs(float(np.dot(np.cross(r_hat, t_hat), n_hat)) - 1.0) < 1e-14

        for dv_in in (
            ManeuverDeltaVInput(radial_m_s=1.5),
            ManeuverDeltaVInput(radial_m_s=-1.5),
            ManeuverDeltaVInput(along_track_m_s=2.0),
            ManeuverDeltaVInput(along_track_m_s=-2.0),
            ManeuverDeltaVInput(cross_track_m_s=1.0),
            ManeuverDeltaVInput(cross_track_m_s=-1.0),
            ManeuverDeltaVInput(radial_m_s=0.5, along_track_m_s=-1.2, cross_track_m_s=0.8),
        ):
            dv_sum = maneuver_dynamics.resolve_delta_v(r0, v0, dv_in)
            dv_km_s = np.array([dv_sum.gcrs_vx_km_s, dv_sum.gcrs_vy_km_s, dv_sum.gcrs_vz_km_s])
            assert abs(float(np.linalg.norm(dv_km_s)) - dv_sum.magnitude_km_s) < 1e-14
            dv_roundtrip = maneuver_dynamics.resolve_delta_v(
                r0,
                v0,
                ManeuverDeltaVInput(
                    gcrs_x_m_s=dv_sum.gcrs_x_m_s,
                    gcrs_y_m_s=dv_sum.gcrs_y_m_s,
                    gcrs_z_m_s=dv_sum.gcrs_z_m_s,
                ),
            )
            assert abs(dv_roundtrip.radial_m_s - dv_sum.radial_m_s) < 1e-11
            assert abs(dv_roundtrip.along_track_m_s - dv_sum.along_track_m_s) < 1e-11
            assert abs(dv_roundtrip.cross_track_m_s - dv_sum.cross_track_m_s) < 1e-11

            v_after = v0 + dv_km_s
            de_actual = 0.5 * float(np.dot(v_after, v_after) - np.dot(v0, v0))
            de_expected = float(np.dot(v0, dv_km_s)) + 0.5 * float(np.dot(dv_km_s, dv_km_s))
            assert abs(de_actual - de_expected) < 1e-12

            dh_actual = np.cross(r0, v_after) - np.cross(r0, v0)
            dh_expected = np.cross(r0, dv_km_s)
            assert float(np.linalg.norm(dh_actual - dh_expected)) < 1e-11


class TestConvergenceAndDenseOutput:
    def test_default_vs_tighter_dop853_and_radau_and_dense_interpolation(self):
        r0, v0 = _solve_kepler_state(7150.0, 0.02, math.radians(53.0), 0.1, 0.2, 0.0)
        k_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dur = 259200.0

        sol_def = maneuver_dynamics.integrate_orbit_dop853(
            BASE_TIME, r0, v0, dur, DynamicsModelType.CENTRAL_PLUS_J2, k_axis
        )
        sol_tight = maneuver_dynamics.integrate_orbit_dop853(
            BASE_TIME, r0, v0, dur, DynamicsModelType.CENTRAL_PLUS_J2, k_axis,
            rtol=1e-12, atol_pos_km=1e-11, atol_vel_km_s=1e-14, max_step_seconds=10.0, max_evaluations=500000,
        )
        t_irr = np.array([0.0, 17.3, 193.7, 3611.9, 43217.4, 172801.2, dur], dtype=np.float64)
        p_def, v_def = sol_def.evaluate_elapsed(t_irr)
        p_tight, v_tight = sol_tight.evaluate_elapsed(t_irr)
        assert float(np.max(np.linalg.norm(p_def - p_tight, axis=1))) * 1000.0 <= 10.0
        assert float(np.max(np.linalg.norm(v_def - v_tight, axis=1))) * 100000.0 <= 1.0

        def radau_rhs(_t, y):
            r = y[:3]
            v = y[3:]
            acc = maneuver_dynamics.acceleration_central_gravity(r) + maneuver_dynamics.acceleration_j2(r, k_axis)
            return np.concatenate((v, acc))

        res_radau = solve_ivp(
            radau_rhs, (0.0, 21600.0), np.concatenate((r0, v0)),
            method="Radau", rtol=1e-10, atol=1e-11, dense_output=True,
        )
        t_sub = np.array([0.0, 45.2, 1234.5, 10800.1, 21600.0])
        p_d6, v_d6 = sol_def.evaluate_elapsed(t_sub)
        p_r6 = res_radau.sol(t_sub)[:3, :].T
        assert float(np.max(np.linalg.norm(p_d6 - p_r6, axis=1))) * 1000.0 <= 1.0

        with pytest.raises(InvalidParametersError):
            sol_def.evaluate_elapsed(-1.0)
        with pytest.raises(InvalidParametersError):
            sol_def.evaluate_elapsed(dur + 1.0)


class TestManeuverReliabilityAndIntegration:
    def test_earth_intersection_detected_between_coarse_samples(self):
        r0 = np.array([6550.0, 0.0, 0.0], dtype=np.float64)
        v0 = np.array([0.0, 4.0, 0.0], dtype=np.float64)
        k_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        sol = maneuver_dynamics.integrate_orbit_dop853(
            BASE_TIME, r0, v0, 3600.0, DynamicsModelType.CENTRAL_PLUS_J2, k_axis
        )
        assert sol.status == IntegrationStatus.EARTH_INTERSECTION_TERMINATED
        assert sol.termination_time_utc is not None
        assert sol.final_t_sec < 1000.0

    def test_context_validation_debris_conjunction_and_budget_rejection(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        with pytest.raises(InvalidParametersError, match="debris"):
            maneuver_service.build_simulation_context(34454, BASE_TIME, horizon_hours=2.0)

        ctx, rec = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=2.0)
        assert ctx.target_norad_id == 25544
        assert ctx.dynamics.dynamics_model == DynamicsModelType.CENTRAL_PLUS_J2

        with pytest.raises(InvalidParametersError, match="Conflicting"):
            maneuver_service.simulate_impulsive_maneuver(
                ctx, ManeuverDeltaVInput(along_track_m_s=1.0, gcrs_x_m_s=1.0)
            )
        with pytest.raises(InvalidParametersError, match="exceeds"):
            maneuver_service.simulate_impulsive_maneuver(
                ctx, ManeuverDeltaVInput(along_track_m_s=500.0)
            )

        ctx_low_eval, _ = maneuver_service.build_simulation_context(
            25544, BASE_TIME, horizon_hours=2.0, max_evaluations=100
        )
        res_budget, handle_budget = maneuver_service.simulate_impulsive_maneuver(
            ctx_low_eval, ManeuverDeltaVInput(along_track_m_s=0.5)
        )
        assert res_budget.integration_status == IntegrationStatus.EVALUATION_BUDGET_EXCEEDED
        assert res_budget.suitability_status == SimulationSuitabilityStatus.UNSUITABLE_FAILED_OR_TERMINATED
        assert res_budget.maneuver_induced_deviations is None
        assert handle_budget is None

        bad_conj = ConjunctionEvent(
            event_id="c1",
            dataset_id="wrong-dataset",
            tca_utc=BASE_TIME + timedelta(hours=1),
            minimum_separation_km=1.0,
            relative_speed_km_s=10.0,
            relative_position_gcrs_km=CartesianPosition(x_km=1.0, y_km=0.0, z_km=0.0),
            relative_velocity_gcrs_km_s=CartesianVelocity(vx_km_s=10.0, vy_km_s=0.0, vz_km_s=0.0, speed_km_s=10.0),
            time_until_tca_seconds=3600.0,
            has_passed=False,
            refinement_status="converged",
            object_a=ConjunctionObjectState(
                object_name="ISS", norad_cat_id=25544, category=SatelliteCategory.ISS,
                retrieved_at_utc=BASE_TIME,
                position_gcrs_km=CartesianPosition(x_km=7000.0, y_km=0.0, z_km=0.0),
                velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=7.5, vz_km_s=0.0, speed_km_s=7.5),
                freshness=DataFreshness.FRESH, data_source_status="live",
            ),
            object_b=ConjunctionObjectState(
                object_name="DEB", norad_cat_id=34454, category=SatelliteCategory.DEBRIS,
                retrieved_at_utc=BASE_TIME,
                position_gcrs_km=CartesianPosition(x_km=7001.0, y_km=0.0, z_km=0.0),
                velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=-7.5, vz_km_s=0.0, speed_km_s=7.5),
                freshness=DataFreshness.FRESH, data_source_status="live",
            ),
        )
        with pytest.raises(InvalidParametersError):
            maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=4.0, conjunction=bad_conj)

        forged_conj = bad_conj.model_copy(update={"dataset_id": ctx.dataset_id})
        with pytest.raises(InvalidParametersError, match="trusted"):
            maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=4.0, conjunction=forged_conj)

        def conj_eval(obj_idx, timestamps):
            n_t = len(timestamps)
            pos = np.full((n_t, 3), 20000.0 + obj_idx * 1000.0, dtype=np.float64)
            vel = np.zeros((n_t, 3), dtype=np.float64)
            vel[:, 1] = 3.0
            mask = np.ones(n_t, dtype=bool)
            all_recs = sorted(
                satellite_service.get_all_satellites()[0],
                key=lambda r: (r.norad_cat_id, r.category.value),
            )
            rec = all_recs[obj_idx]
            for ti, dt in enumerate(timestamps):
                off = (dt - BASE_TIME).total_seconds()
                if rec.norad_cat_id == 25544:
                    pos[ti] = np.array([7000.0, (off - 3600.0) * 7.5, 0.0])
                    vel[ti] = np.array([0.0, 7.5, 0.0])
                elif rec.norad_cat_id == 34454:
                    pos[ti] = np.array([7001.0, (3600.0 - off) * 7.5, 0.0])
                    vel[ti] = np.array([0.0, -7.5, 0.0])
            return pos, vel, mask

        scr = collision_service.screen_collisions(
            mode=ScreeningMode.SATELLITES_VS_DEBRIS,
            start_time=BASE_TIME,
            horizon_hours=4.0,
            threshold_km=50.0,
            evaluator=conj_eval,
        )
        real_conj = [e for e in scr.events if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {25544, 34454}][0]
        sec_id = 34454

        with pytest.raises(InvalidParametersError, match="post-TCA"):
            maneuver_service.build_simulation_context(
                25544,
                BASE_TIME,
                horizon_hours=1.5,
                evaluation_reference_time_utc=BASE_TIME,
                conjunction=real_conj,
                post_tca_observation_hours=2.0,
            )

        ctx_c, _ = maneuver_service.build_simulation_context(
            25544,
            BASE_TIME,
            horizon_hours=4.0,
            evaluation_reference_time_utc=BASE_TIME,
            conjunction=real_conj,
            conjunction_screening_completeness=scr.summary.completeness,
            post_tca_observation_hours=2.0,
        )
        res_zero, h_zero = maneuver_service.simulate_impulsive_maneuver(ctx_c, ManeuverDeltaVInput())
        assert res_zero.integration_status == IntegrationStatus.COMPLETED
        assert res_zero.maneuver_induced_deviations is not None
        assert res_zero.maneuver_induced_deviations.max_position_diff_km == 0.0
        assert res_zero.maneuver_induced_deviations.max_velocity_diff_km_s == 0.0
        assert res_zero.capability_status == ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL

        assert h_zero is not None
        p_anc, v_anc, ok_anc = h_zero.evaluate_anchored_sgp4_at(BASE_TIME + timedelta(hours=1))
        p_sgp, v_sgp, ok_sgp = h_zero.evaluate_sgp4_at(BASE_TIME + timedelta(hours=1))
        assert ok_anc and ok_sgp
        assert np.allclose(p_anc, p_sgp, atol=1e-12)
        assert np.allclose(v_anc, v_sgp, atol=1e-15)

        p_anc[0] = 0.0
        p_anc2, _, _ = h_zero.evaluate_anchored_sgp4_at(BASE_TIME + timedelta(hours=1))
        assert p_anc2[0] != 0.0

        deb_rec = satellite_service.get_satellite_by_norad_id(sec_id)
        assert deb_rec is not None
        d2, dd2 = h_zero.squared_relative_distance_and_derivative(BASE_TIME + timedelta(hours=1), deb_rec)
        assert math.isfinite(d2) and math.isfinite(dd2)
        h_zero.release()
        maneuver_service.release_simulation_context(ctx_c)

    def test_baseline_cache_reuse_concurrent_requests_and_strict_json(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=2.0)
        res_1, _ = maneuver_service.simulate_impulsive_maneuver(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))
        res_2, _ = maneuver_service.simulate_impulsive_maneuver(ctx, ManeuverDeltaVInput(along_track_m_s=1.0))
        assert res_1.baseline_reused_from_cache is False
        assert res_2.baseline_reused_from_cache is True

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(maneuver_service.simulate_impulsive_maneuver, ctx, ManeuverDeltaVInput(radial_m_s=0.5))
            f2 = pool.submit(maneuver_service.simulate_impulsive_maneuver, ctx, ManeuverDeltaVInput(cross_track_m_s=0.5))
            r1, _ = f1.result(timeout=15.0)
            r2, _ = f2.result(timeout=15.0)
        assert r1.integration_status == IntegrationStatus.COMPLETED
        assert r2.integration_status == IntegrationStatus.COMPLETED

        json.dumps(res_2.model_dump(mode="json"), allow_nan=False)


class TestPhase4BHardening:
    def test_deep_immutability_and_forged_context_rejection(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, rec = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=2.0)
        with pytest.raises(ValidationError):
            setattr(ctx, "target_norad_id", 44713)
        with pytest.raises(ValidationError):
            setattr(ctx.dynamics, "mu_earth_km3_s2", 1.0)
        with pytest.raises(ValidationError):
            setattr(ctx.solver_settings, "rtol", 1e-2)
        with pytest.raises(ValidationError):
            setattr(ctx.target_record_snapshot, "norad_cat_id", 44713)

        forged = ctx.model_copy(update={"target_norad_id": 44713})
        with pytest.raises(InvalidParametersError, match="target_norad_id"):
            maneuver_service.simulate_impulsive_maneuver_lightweight(forged, ManeuverDeltaVInput())

        other_rec = satellite_service.get_satellite_by_norad_id(44713)
        assert other_rec is not None
        with pytest.raises(InvalidParametersError, match="conflicts"):
            maneuver_service.simulate_impulsive_maneuver(ctx, ManeuverDeltaVInput(), target_record=other_rec)

    def test_continuous_earth_intersection_near_surface_and_backward_intersection(self):
        k_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        mu = maneuver_dynamics.MU_EARTH_KM3_S2

        r_p = 6370.0
        r_a = 7200.0
        a_km = 0.5 * (r_p + r_a)
        v_a = math.sqrt(mu * (2.0 / r_a - 1.0 / a_km))
        sol_shallow = maneuver_dynamics.integrate_orbit_dop853(
            BASE_TIME,
            np.array([r_a, 0.0, 0.0]),
            np.array([0.0, v_a, 0.0]),
            3600.0,
            DynamicsModelType.CENTRAL_GRAVITY_ONLY,
            k_axis,
        )
        assert sol_shallow.status == IntegrationStatus.EARTH_INTERSECTION_TERMINATED

        r_safe = 6420.0
        v_safe = math.sqrt(mu / r_safe)
        sol_safe = maneuver_dynamics.integrate_orbit_dop853(
            BASE_TIME,
            np.array([r_safe, 0.0, 0.0]),
            np.array([0.0, v_safe, 0.0]),
            1800.0,
            DynamicsModelType.CENTRAL_GRAVITY_ONLY,
            k_axis,
        )
        assert sol_safe.status == IntegrationStatus.COMPLETED

        sol_back = maneuver_dynamics.integrate_orbit_dop853(
            BASE_TIME,
            np.array([6550.0, 0.0, 0.0]),
            np.array([0.0, -4.0, 0.0]),
            -3600.0,
            DynamicsModelType.CENTRAL_GRAVITY_ONLY,
            k_axis,
        )
        assert sol_back.status == IntegrationStatus.EARTH_INTERSECTION_TERMINATED

        with pytest.raises(InvalidParametersError):
            maneuver_dynamics.integrate_orbit_dop853(
                BASE_TIME,
                np.array([6370.0, 0.0, 0.0]),
                np.array([0.0, 7.9, 0.0]),
                600.0,
                DynamicsModelType.CENTRAL_GRAVITY_ONLY,
                k_axis,
            )

        with pytest.raises(InvalidParametersError, match="rtol"):
            maneuver_dynamics.integrate_orbit_dop853(
                BASE_TIME,
                np.array([7000.0, 0.0, 0.0]),
                np.array([0.0, 7.5, 0.0]),
                600.0,
                DynamicsModelType.CENTRAL_GRAVITY_ONLY,
                k_axis,
                rtol=1e-20,
            )

    def test_derivative_consistency_sampling_independence_and_lightweight_equivalence(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=2.0)
        lw = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=1.0))
        res_60 = maneuver_service.to_full_simulation_result(lw, output_step_seconds=60)
        res_600 = maneuver_service.to_full_simulation_result(lw, output_step_seconds=600)

        assert res_60.model_disagreement == res_600.model_disagreement
        assert res_60.maneuver_induced_deviations == res_600.maneuver_induced_deviations
        assert res_60.suitability_status == res_600.suitability_status

        assert lw.trajectory_handle is not None
        deb_rec = satellite_service.get_satellite_by_norad_id(34454)
        assert deb_rec is not None
        t_chk = BASE_TIME + timedelta(minutes=45)
        for h_fd in (1e-2, 1e-1):
            d2_c, dd2_c = lw.trajectory_handle.squared_relative_distance_and_derivative(t_chk, deb_rec)
            d2_p, _ = lw.trajectory_handle.squared_relative_distance_and_derivative(t_chk + timedelta(seconds=h_fd), deb_rec)
            d2_m, _ = lw.trajectory_handle.squared_relative_distance_and_derivative(t_chk - timedelta(seconds=h_fd), deb_rec)
            fd_dd2 = (d2_p - d2_m) / (2.0 * h_fd)
            assert abs(fd_dd2 - dd2_c) / max(1.0, abs(dd2_c)) < 1e-4

        res_step10, _ = maneuver_service.simulate_impulsive_maneuver(
            ctx, ManeuverDeltaVInput(along_track_m_s=1.0), output_step_seconds=10
        )
        assert res_step10.baseline_reused_from_cache is True

        maneuver_service.clear_maneuver_cache()
        started = threading.Event()
        release = threading.Event()
        orig_int = maneuver_service.integrate_orbit_dop853

        def slow_int(*args, **kwargs):
            started.set()
            release.wait(timeout=5.0)
            return orig_int(*args, **kwargs)

        with patch.object(maneuver_service, "integrate_orbit_dop853", side_effect=slow_int):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(maneuver_service.simulate_impulsive_maneuver_lightweight, ctx, ManeuverDeltaVInput())
                assert started.wait(timeout=5.0)
                maneuver_service.clear_maneuver_cache()
                assert len(maneuver_service._baseline_inflight) == 1
                f2 = pool.submit(maneuver_service.simulate_impulsive_maneuver_lightweight, ctx, ManeuverDeltaVInput())
                release.set()
                lw1 = f1.result(timeout=15.0)
                lw2 = f2.result(timeout=15.0)
        assert lw1.integration_status == IntegrationStatus.COMPLETED
        assert lw2.integration_status == IntegrationStatus.COMPLETED
        assert len(maneuver_service._baseline_cache) == 0


def _make_quad_segment(t_old: float, t_new: float, r_start: float, r_end: float, delta_mid: float) -> Dop853DenseOutput:
    y_old = np.array([r_start, 0.0, 0.0, 0.0, 7.5, 0.0], dtype=np.float64)
    f_mat = np.zeros((7, 6), dtype=np.float64)
    f_mat[0, 0] = r_end - r_start
    f_mat[1, 0] = 4.0 * delta_mid
    return Dop853DenseOutput(t_old, t_new, y_old, f_mat)


class TestPhase4BClosureContinuousDomain:
    def test_entry_exit_tangency_near_surface_and_margin_fixtures(self):
        k_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        re = maneuver_dynamics.RE_EARTH_KM

        seg_entry_exit = _make_quad_segment(0.0, 60.0, 6400.0, 6400.0, -30.0)
        sol_ee = OdeSolution(np.array([0.0, 60.0]), [seg_entry_exit])
        res_ee = maneuver_dynamics._validate_continuous_domain(sol_ee, sol_ee.ts, k_axis, 6356.75, 100000.0)
        assert res_ee.status == ContinuousDomainStatus.EARTH_INTERSECTION
        assert res_ee.violating_interval_t_sec is not None
        assert 0.0 < res_ee.last_valid_t_sec < 30.0

        seg_tangent = _make_quad_segment(0.0, 60.0, 6400.0, 6400.0, re - 6400.0)
        sol_tan = OdeSolution(np.array([0.0, 60.0]), [seg_tangent])
        res_tan = maneuver_dynamics._validate_continuous_domain(sol_tan, sol_tan.ts, k_axis, 6356.75, 100000.0)
        assert res_tan.status == ContinuousDomainStatus.UNRESOLVED

        seg_valid_near = _make_quad_segment(0.0, 60.0, 6400.0, 6400.0, (re + 0.5) - 6400.0)
        sol_vn = OdeSolution(np.array([0.0, 60.0]), [seg_valid_near])
        res_vn = maneuver_dynamics._validate_continuous_domain(sol_vn, sol_vn.ts, k_axis, 6356.75, 100000.0)
        assert res_vn.status == ContinuousDomainStatus.VALID
        assert res_vn.last_valid_t_sec == 60.0

        seg_margin = _make_quad_segment(0.0, 60.0, 6400.0, 6400.0, (re + 1e-13) - 6400.0)
        sol_mg = OdeSolution(np.array([0.0, 60.0]), [seg_margin])
        res_mg = maneuver_dynamics._validate_continuous_domain(sol_mg, sol_mg.ts, k_axis, 6356.75, 100000.0)
        assert res_mg.status == ContinuousDomainStatus.UNRESOLVED

    def test_min_max_radius_earliest_event_and_budgets(self):
        k_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        seg_rmin = _make_quad_segment(0.0, 60.0, 6400.0, 6400.0, -20.0)
        sol_rmin = OdeSolution(np.array([0.0, 60.0]), [seg_rmin])
        res_rmin = maneuver_dynamics._validate_continuous_domain(sol_rmin, sol_rmin.ts, k_axis, 6390.0, 100000.0)
        assert res_rmin.status == ContinuousDomainStatus.RADIUS_OUT_OF_DOMAIN

        seg_rmax = _make_quad_segment(0.0, 60.0, 99990.0, 99990.0, 20.0)
        sol_rmax = OdeSolution(np.array([0.0, 60.0]), [seg_rmax])
        res_rmax = maneuver_dynamics._validate_continuous_domain(sol_rmax, sol_rmax.ts, k_axis, 6356.75, 100000.0)
        assert res_rmax.status == ContinuousDomainStatus.RADIUS_OUT_OF_DOMAIN

        seg0_rmin = _make_quad_segment(0.0, 60.0, 6400.0, 6400.0, -20.0)
        seg1_earth = _make_quad_segment(60.0, 120.0, 6400.0, 6400.0, -30.0)
        sol_multi = OdeSolution(np.array([0.0, 60.0, 120.0]), [seg0_rmin, seg1_earth])
        res_multi = maneuver_dynamics._validate_continuous_domain(sol_multi, sol_multi.ts, k_axis, 6390.0, 100000.0)
        assert res_multi.status == ContinuousDomainStatus.RADIUS_OUT_OF_DOMAIN
        assert res_multi.violating_interval_t_sec is not None
        assert res_multi.violating_interval_t_sec[1] <= 60.0

        seg0_tan = _make_quad_segment(0.0, 60.0, 6400.0, 6400.0, maneuver_dynamics.RE_EARTH_KM - 6400.0)
        sol_unres_first = OdeSolution(np.array([0.0, 60.0, 120.0]), [seg0_tan, seg1_earth])
        res_uf = maneuver_dynamics._validate_continuous_domain(sol_unres_first, sol_unres_first.ts, k_axis, 6356.75, 100000.0)
        assert res_uf.status == ContinuousDomainStatus.UNRESOLVED
        assert res_uf.violating_interval_t_sec is not None
        assert res_uf.violating_interval_t_sec[1] <= 60.0

        res_depth = maneuver_dynamics._validate_continuous_domain(
            sol_unres_first, sol_unres_first.ts, k_axis, 6356.75, 100000.0, max_depth=2
        )
        assert res_depth.status == ContinuousDomainStatus.UNRESOLVED

        seg_ok1 = _make_quad_segment(0.0, 60.0, 7000.0, 7000.0, 0.0)
        seg_ok2 = _make_quad_segment(60.0, 120.0, 7000.0, 7000.0, 0.0)
        sol_two = OdeSolution(np.array([0.0, 60.0, 120.0]), [seg_ok1, seg_ok2])
        res_int_budget = maneuver_dynamics._validate_continuous_domain(
            sol_two, sol_two.ts, k_axis, 6356.75, 100000.0, max_intervals=1
        )
        assert res_int_budget.status == ContinuousDomainStatus.UNRESOLVED

        seg_nan = _make_quad_segment(0.0, 60.0, 7000.0, 7000.0, float("nan"))
        sol_nan = OdeSolution(np.array([0.0, 60.0]), [seg_nan])
        res_nan = maneuver_dynamics._validate_continuous_domain(sol_nan, sol_nan.ts, k_axis, 6356.75, 100000.0)
        assert res_nan.status == ContinuousDomainStatus.UNRESOLVED

        class _MismatchSeg(Dop853DenseOutput):
            def _call_impl(self, t):
                return super()._call_impl(t) + 1.0

        seg_bad = _MismatchSeg(0.0, 60.0, np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]), np.zeros((7, 6)))
        sol_bad = OdeSolution(np.array([0.0, 60.0]), [seg_bad])
        res_bad = maneuver_dynamics._validate_continuous_domain(sol_bad, sol_bad.ts, k_axis, 6356.75, 100000.0)
        assert res_bad.status == ContinuousDomainStatus.UNRESOLVED


class TestPhase4BClosureImmutabilityAndAuthenticity:
    def test_deep_immutability_of_nested_fields_handles_arrays_and_results(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        with pytest.raises(ValidationError):
            setattr(ctx.initial_pre_maneuver_state.position_gcrs_km, "x_km", 9999.0)
        with pytest.raises(ValidationError):
            setattr(ctx.initial_pre_maneuver_state.velocity_gcrs_km_s, "vx_km_s", 99.0)
        with pytest.raises(ValidationError):
            setattr(ctx.reliability_config, "min_supported_radius_km", 1000.0)
        with pytest.raises(TypeError):
            ctx.raw_omm_items[0] = ("X", "Y")

        res1, h1 = maneuver_service.simulate_impulsive_maneuver(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))
        res2, h2 = maneuver_service.simulate_impulsive_maneuver(ctx, ManeuverDeltaVInput(along_track_m_s=1.0))
        assert h1 is not None and h2 is not None

        with pytest.raises(AttributeError):
            setattr(h1, "context", ctx)
        with pytest.raises(AttributeError):
            setattr(h1, "_baseline_sol", None)
        with pytest.raises(ValidationError):
            setattr(res1, "suitability_status", SimulationSuitabilityStatus.SUITABLE_FOR_FURTHER_ASSESSMENT)
        with pytest.raises(ValidationError):
            setattr(res1.baseline_numerical_trajectory.positions_gcrs_km[0], "x_km", 0.0)

        p1, v1 = h1.evaluate_baseline_at(BASE_TIME + timedelta(minutes=30))
        p1_orig = p1.copy()
        p1[:] = 0.0
        v1[:] = 0.0
        p2, _ = h2.evaluate_baseline_at(BASE_TIME + timedelta(minutes=30))
        assert np.allclose(p2, p1_orig, atol=1e-12)
        h1.release()
        h2.release()

    def test_trusted_evidence_forgery_cache_eviction_and_dataset_refresh(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        def conj_eval(obj_idx, timestamps):
            n_t = len(timestamps)
            pos = np.full((n_t, 3), 25000.0 + obj_idx * 1000.0, dtype=np.float64)
            vel = np.zeros((n_t, 3), dtype=np.float64)
            vel[:, 1] = 3.0
            mask = np.ones(n_t, dtype=bool)
            all_recs = sorted(
                satellite_service.get_all_satellites()[0],
                key=lambda r: (r.norad_cat_id, r.category.value),
            )
            rec = all_recs[obj_idx]
            for ti, dt in enumerate(timestamps):
                off = (dt - BASE_TIME).total_seconds()
                if rec.norad_cat_id == 25544:
                    pos[ti] = np.array([7000.0, (off - 3600.0) * 7.5, 0.0])
                    vel[ti] = np.array([0.0, 7.5, 0.0])
                elif rec.norad_cat_id == 34454:
                    pos[ti] = np.array([7001.0, (3600.0 - off) * 7.5, 0.0])
                    vel[ti] = np.array([0.0, -7.5, 0.0])
            return pos, vel, mask

        scr = collision_service.screen_collisions(
            mode=ScreeningMode.SATELLITES_VS_DEBRIS,
            start_time=BASE_TIME,
            horizon_hours=4.0,
            threshold_km=50.0,
            evaluator=conj_eval,
        )
        ev = [e for e in scr.events if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {25544, 34454}][0]

        forged_sep = ev.model_copy(update={"minimum_separation_km": ev.minimum_separation_km + 0.1})
        with pytest.raises(InvalidParametersError, match="trusted"):
            maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=4.0, evaluation_reference_time_utc=BASE_TIME, conjunction=forged_sep)

        forged_tca = ev.model_copy(update={"tca_utc": ev.tca_utc + timedelta(seconds=10)})
        with pytest.raises(InvalidParametersError, match="trusted"):
            maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=4.0, evaluation_reference_time_utc=BASE_TIME, conjunction=forged_tca)

        ctx, _ = maneuver_service.build_simulation_context(
            25544, BASE_TIME, horizon_hours=4.0, evaluation_reference_time_utc=BASE_TIME, conjunction=ev
        )
        forged_dyn = ctx.model_copy(update={"dynamics": ctx.dynamics.model_copy(update={"mu_earth_km3_s2": 398600.0})})
        forged_dyn = forged_dyn.model_copy(
            update={
                "context_id": maneuver_service._compute_context_id(
                    forged_dyn.dataset_id,
                    forged_dyn.dataset_metadata_digest,
                    forged_dyn.dataset_token_digest,
                    forged_dyn.target_record_snapshot,
                    forged_dyn.secondary_record_snapshot,
                    forged_dyn.initial_pre_maneuver_state,
                    forged_dyn.evaluation_reference_time_utc,
                    forged_dyn.maneuver_time_utc,
                    forged_dyn.simulation_start_utc,
                    forged_dyn.simulation_end_utc,
                    forged_dyn.dynamics,
                    forged_dyn.solver_settings,
                    forged_dyn.reliability_config,
                    forged_dyn.conjunction_event_id,
                    forged_dyn.conjunction_evidence_id,
                    forged_dyn.conjunction_original_tca_utc,
                    forged_dyn.conjunction_original_separation_km,
                    forged_dyn.conjunction_post_tca_observation_hours,
                    forged_dyn.conjunction_refinement_status,
                    forged_dyn.conjunction_screening_completeness,
                    forged_dyn.offline_mode,
                )
            }
        )
        assert forged_dyn.dynamics.mu_earth_km3_s2 == 398600.0

        collision_service.clear_collision_cache()
        satellite_service.reset_cache()
        lw = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))
        assert lw.integration_status == IntegrationStatus.COMPLETED
        assert lw.trajectory_handle is not None
        lw.trajectory_handle.release()
        maneuver_service.release_simulation_context(ctx)
        stats_after = collision_service.get_trusted_evidence_stats()
        assert stats_after["referenced_entries"] == 0
        assert stats_after["active_leases"] == 0


class TestPhase4BClosureConcurrencyAndResources:
    def test_independent_execution_queue_and_waiter_limits(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx_list = [
            maneuver_service.build_simulation_context(25544, BASE_TIME + timedelta(seconds=k), horizon_hours=1.0)[0]
            for k in range(5)
        ]

        active_now = 0
        peak_active = 0
        count_lock = threading.Lock()
        two_entered = threading.Event()
        release_workers = threading.Event()
        orig_int = maneuver_service.integrate_orbit_dop853

        def synced_int(*args, **kwargs):
            nonlocal active_now, peak_active
            with count_lock:
                active_now += 1
                peak_active = max(peak_active, active_now)
                if active_now >= 2:
                    two_entered.set()
            release_workers.wait(timeout=5.0)
            try:
                return orig_int(*args, **kwargs)
            finally:
                with count_lock:
                    active_now -= 1

        with (
            patch.object(config, "MANEUVER_MAX_CONCURRENT_INTEGRATIONS", 2),
            patch.object(config, "MANEUVER_MAX_QUEUED_INTEGRATIONS", 1),
            patch.object(config, "MANEUVER_QUEUE_TIMEOUT_SECONDS", 2.0),
            patch.object(maneuver_service, "integrate_orbit_dop853", side_effect=synced_int),
        ):
            maneuver_service.reset_concurrency_stats()
            with ThreadPoolExecutor(max_workers=5) as pool:
                futs = [
                    pool.submit(maneuver_service.simulate_impulsive_maneuver_lightweight, c, ManeuverDeltaVInput())
                    for c in ctx_list
                ]
                assert two_entered.wait(timeout=5.0)
                deadline = threading.Event()
                deadline.wait(0.15)
                release_workers.set()
                outcomes = []
                for f in futs:
                    try:
                        outcomes.append(("ok", f.result(timeout=10.0)))
                    except maneuver_service.ManeuverOverloadError as exc:
                        outcomes.append(("overload", str(exc)))

        stats = maneuver_service.get_concurrency_stats()
        assert peak_active <= 2
        assert stats["peak_active_integrations"] <= 2
        assert stats["peak_queued_integrations"] <= 1
        assert stats["rejected_requests"] >= 2
        assert stats["active_integrations"] == 0
        assert stats["queued_integrations"] == 0
        assert any(kind == "overload" for kind, _ in outcomes)
        for kind, val in outcomes:
            if kind == "ok" and val.trajectory_handle is not None:
                val.trajectory_handle.release()

    def test_single_flight_waiter_limit_owner_failure_and_memory_lifecycle(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        owner_started = threading.Event()
        release_owner = threading.Event()

        def failing_int(*args, **kwargs):
            owner_started.set()
            release_owner.wait(timeout=5.0)
            raise RuntimeError("injected integration failure")

        with (
            patch.object(config, "MANEUVER_MAX_SINGLE_FLIGHT_WAITERS", 1),
            patch.object(maneuver_service, "integrate_orbit_dop853", side_effect=failing_int),
        ):
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_owner = pool.submit(maneuver_service.simulate_impulsive_maneuver_lightweight, ctx, ManeuverDeltaVInput())
                assert owner_started.wait(timeout=5.0)
                f_w1 = pool.submit(maneuver_service.simulate_impulsive_maneuver_lightweight, ctx, ManeuverDeltaVInput())
                threading.Event().wait(0.1)
                f_w2 = pool.submit(maneuver_service.simulate_impulsive_maneuver_lightweight, ctx, ManeuverDeltaVInput())
                with pytest.raises(maneuver_service.ManeuverOverloadError):
                    f_w2.result(timeout=5.0)
                release_owner.set()
                with pytest.raises(RuntimeError, match="injected"):
                    f_owner.result(timeout=5.0)
                with pytest.raises(RuntimeError, match="injected"):
                    f_w1.result(timeout=5.0)

        refs_before = maneuver_service.get_resource_stats()["retained_solution_refs"]
        lw_ok = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput())
        assert lw_ok.integration_status == IntegrationStatus.COMPLETED
        h = lw_ok.trajectory_handle
        assert h is not None
        maneuver_service.clear_maneuver_cache()
        stats_retained = maneuver_service.get_resource_stats()
        assert stats_retained["retained_only_solution_bytes"] > 0
        h.release()
        h.release()
        assert maneuver_service.get_resource_stats()["retained_solution_refs"] == refs_before
        with pytest.raises(InvalidParametersError, match="released"):
            h.evaluate_baseline_at(BASE_TIME + timedelta(minutes=10))

        with patch.object(config, "MANEUVER_ENGINE_MEMORY_BUDGET_MB", 0.001):
            with pytest.raises(maneuver_service.ManeuverOverloadError, match="budget"):
                maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))

        with patch.object(config, "MANEUVER_MAX_INTEGRATION_STEPS", 5):
            ctx_steps, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
            lw_steps = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_steps, ManeuverDeltaVInput())
            assert lw_steps.integration_status == IntegrationStatus.EVALUATION_BUDGET_EXCEEDED


class TestPhase4BClosureAnchoredAndSuitability:
    def test_anchored_domain_rejection_and_suitability_gates(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        lw = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))
        h = lw.trajectory_handle
        assert h is not None

        t_mid = BASE_TIME + timedelta(minutes=30)
        dom_anc, pts_ok = h.validate_anchored_interval([BASE_TIME, t_mid])
        assert dom_anc == ContinuousDomainStatus.UNRESOLVED
        assert pts_ok is True

        def fake_eval_ts(sol_self, ts):
            if sol_self is h._maneuvered_sol:
                return np.array([[1000.0, 0.0, 0.0]]), np.array([[0.0, 7.5, 0.0]])
            return np.array([[7000.0, 0.0, 0.0]]), np.array([[0.0, 7.5, 0.0]])

        with patch.object(maneuver_dynamics.IntegratedOrbitSolution, "evaluate_timestamps", new=fake_eval_ts):
            _, _, ok_inside = h.evaluate_anchored_sgp4_at(t_mid)
            assert ok_inside is False
            deb_rec = satellite_service.get_satellite_by_norad_id(34454)
            assert deb_rec is not None
            with pytest.raises(PropagationFailedError):
                h.relative_distance_at(t_mid, deb_rec, use_anchored=True)

        h.release()

        ctx_no_epoch = ctx.model_copy(update={"orbital_epoch_utc": None})
        assert (
            maneuver_service._compute_suitability_status(
                ctx_no_epoch, lw.integration_status, lw.numerical_diagnostics, lw.model_disagreement
            )
            == SimulationSuitabilityStatus.REQUIRES_ADDITIONAL_VALIDATION
        )

        lw_tiny = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=1e-6))
        assert lw_tiny.numerical_diagnostics.small_maneuver_near_resolution is True
        assert lw_tiny.suitability_status != SimulationSuitabilityStatus.SUITABLE_FOR_FURTHER_ASSESSMENT
        if lw_tiny.trajectory_handle is not None:
            lw_tiny.trajectory_handle.release()


class TestPhase4BTargetedClosureRegression:
    def _setup_mock_conj(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        def conj_eval(obj_idx, timestamps):
            n_t = len(timestamps)
            pos = np.full((n_t, 3), 25000.0 + obj_idx * 1000.0, dtype=np.float64)
            vel = np.zeros((n_t, 3), dtype=np.float64)
            vel[:, 1] = 3.0
            mask = np.ones(n_t, dtype=bool)
            all_recs = sorted(
                satellite_service.get_all_satellites()[0],
                key=lambda r: (r.norad_cat_id, r.category.value),
            )
            rec = all_recs[obj_idx]
            for ti, dt in enumerate(timestamps):
                off = (dt - BASE_TIME).total_seconds()
                if rec.norad_cat_id == 25544:
                    pos[ti] = np.array([7000.0, (off - 3600.0) * 7.5, 0.0])
                    vel[ti] = np.array([0.0, 7.5, 0.0])
                elif rec.norad_cat_id == 34454:
                    pos[ti] = np.array([7001.0, (3600.0 - off) * 7.5, 0.0])
                    vel[ti] = np.array([0.0, -7.5, 0.0])
                elif rec.norad_cat_id == 44713:
                    pos[ti] = np.array([8000.0, (off - 5400.0) * 7.0, 0.0])
                    vel[ti] = np.array([0.0, 7.0, 0.0])
                elif rec.norad_cat_id == 34455:
                    pos[ti] = np.array([8002.0, (5400.0 - off) * 7.0, 0.0])
                    vel[ti] = np.array([0.0, -7.0, 0.0])
            return pos, vel, mask

        scr = collision_service.screen_collisions(
            mode=ScreeningMode.SATELLITES_VS_DEBRIS,
            start_time=BASE_TIME,
            horizon_hours=4.0,
            threshold_km=50.0,
            evaluator=conj_eval,
        )
        return scr

    def test_1_actual_numerical_object_release_while_released_handle_retained(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        lw = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))
        h = lw.trajectory_handle
        assert h is not None
        base_ref = weakref.ref(h._baseline_sol)
        man_ref = weakref.ref(h._maneuvered_sol)
        assert base_ref() is not None and man_ref() is not None

        maneuver_service.clear_maneuver_cache()
        h.release()
        gc.collect()
        assert h.is_released is True
        assert h._baseline_sol is None and h._maneuvered_sol is None
        assert base_ref() is None
        assert man_ref() is None

    def test_2_shared_baseline_ownership_after_cache_eviction(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        lw1 = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))
        lw2 = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=1.0))
        h1, h2 = lw1.trajectory_handle, lw2.trajectory_handle
        assert h1 is not None and h2 is not None
        base_ref = weakref.ref(h1._baseline_sol)

        maneuver_service.clear_maneuver_cache()
        assert maneuver_service.get_resource_stats()["retained_only_solution_bytes"] > 0

        h1.release()
        gc.collect()
        assert base_ref() is not None
        p2, _ = h2.evaluate_baseline_at(BASE_TIME + timedelta(minutes=20))
        assert np.isfinite(p2).all()

        h2.release()
        gc.collect()
        assert base_ref() is None
        assert maneuver_service.get_resource_stats()["retained_only_solution_bytes"] == 0

    def test_3_concurrent_evaluation_and_handle_release(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        lw = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))
        h = lw.trajectory_handle
        assert h is not None

        in_eval = threading.Event()
        release_started = threading.Event()
        allow_finish = threading.Event()
        orig_eval = maneuver_dynamics.IntegratedOrbitSolution.evaluate_timestamps

        def blocking_eval(sol_self, ts):
            if not in_eval.is_set():
                in_eval.set()
                allow_finish.wait(timeout=5.0)
            return orig_eval(sol_self, ts)

        errors = []
        with patch.object(maneuver_dynamics.IntegratedOrbitSolution, "evaluate_timestamps", new=blocking_eval):
            def eval_worker():
                try:
                    p, _ = h.evaluate_maneuvered_at(BASE_TIME + timedelta(minutes=15))
                    assert np.isfinite(p).all()
                except Exception as exc:
                    errors.append(exc)

            def rel_worker():
                assert in_eval.wait(timeout=5.0)
                release_started.set()
                h.release()

            t1 = threading.Thread(target=eval_worker)
            t2 = threading.Thread(target=rel_worker)
            t1.start()
            t2.start()
            assert release_started.wait(timeout=5.0)
            allow_finish.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

        assert not errors
        assert h.is_released is True
        with pytest.raises(InvalidParametersError, match="released"):
            h.evaluate_maneuvered_at(BASE_TIME + timedelta(minutes=15))

    def test_4_atomic_temporary_to_retained_memory_ownership_transfer(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        observed_mid_flight = []
        orig_int = maneuver_service.integrate_orbit_dop853

        def spy_int(*args, **kwargs):
            stats_during = maneuver_service.get_resource_stats()
            observed_mid_flight.append(stats_during["temporary_reserved_bytes"])
            return orig_int(*args, **kwargs)

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        with patch.object(maneuver_service, "integrate_orbit_dop853", side_effect=spy_int):
            lw = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))

        assert observed_mid_flight and all(v > 0 for v in observed_mid_flight)
        stats_after = maneuver_service.get_resource_stats()
        assert stats_after["temporary_reserved_bytes"] == 0
        assert stats_after["cached_baseline_bytes"] > 0
        assert stats_after["retained_solution_refs"] >= 2
        if lw.trajectory_handle is not None:
            lw.trajectory_handle.release()

    def test_5_adaptive_step_memory_budget_enforcement(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=2.0, max_step_seconds=1.0)
        call_n = [0]
        orig_est = maneuver_service._estimate_initial_steps_and_bytes

        def tiny_init(*args, **kwargs):
            call_n[0] += 1
            return 10, 4096

        with (
            patch.object(maneuver_service, "_estimate_initial_steps_and_bytes", side_effect=tiny_init),
            patch.object(config, "MANEUVER_ENGINE_MEMORY_BUDGET_MB", 0.05),
        ):
            with pytest.raises(maneuver_service.ManeuverOverloadError, match="budget"):
                maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput())

        assert call_n[0] >= 1
        assert maneuver_service.get_resource_stats()["temporary_reserved_bytes"] == 0

    def test_6_memory_recovery_following_integration_or_assessment_failure(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        refs_before = maneuver_service.get_resource_stats()["retained_solution_refs"]

        with patch.object(maneuver_service, "integrate_orbit_dop853", side_effect=RuntimeError("boom-int")):
            with pytest.raises(RuntimeError, match="boom-int"):
                maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput())
        stats_1 = maneuver_service.get_resource_stats()
        assert stats_1["temporary_reserved_bytes"] == 0
        assert stats_1["retained_solution_refs"] == refs_before

        maneuver_service.clear_maneuver_cache()
        with patch("app.services.orbit_service.propagate_batch", side_effect=RuntimeError("boom-sgp4")):
            with pytest.raises(RuntimeError, match="boom-sgp4"):
                maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput())
        stats_2 = maneuver_service.get_resource_stats()
        assert stats_2["temporary_reserved_bytes"] == 0
        assert stats_2["retained_solution_refs"] == refs_before

    def test_7_repeated_context_release_with_multiple_evidence_owners(self):
        scr = self._setup_mock_conj()
        ev = [e for e in scr.events if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {25544, 34454}][0]

        ctx1, _ = maneuver_service.build_simulation_context(
            25544, BASE_TIME, horizon_hours=4.0, evaluation_reference_time_utc=BASE_TIME, conjunction=ev
        )
        ctx2, _ = maneuver_service.build_simulation_context(
            25544, BASE_TIME, horizon_hours=4.0, evaluation_reference_time_utc=BASE_TIME, conjunction=ev
        )
        lw2 = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx2, ManeuverDeltaVInput(along_track_m_s=0.5))
        h2 = lw2.trajectory_handle
        assert h2 is not None
        assert collision_service.get_trusted_evidence_stats()["active_leases"] == 3

        maneuver_service.release_simulation_context(ctx1)
        maneuver_service.release_simulation_context(ctx1)
        maneuver_service.release_simulation_context(ctx1)
        assert collision_service.get_trusted_evidence_stats()["active_leases"] == 2

        with pytest.raises(InvalidParametersError, match="released"):
            maneuver_service.simulate_impulsive_maneuver_lightweight(ctx1, ManeuverDeltaVInput())

        lw2_b = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx2, ManeuverDeltaVInput())
        assert lw2_b.integration_status == IntegrationStatus.COMPLETED
        if lw2_b.trajectory_handle is not None:
            lw2_b.trajectory_handle.release()

        maneuver_service.release_simulation_context(ctx2)
        assert collision_service.get_trusted_evidence_stats()["active_leases"] == 1
        d = h2.relative_distance_at(BASE_TIME + timedelta(hours=1))
        assert math.isfinite(d)
        h2.release()
        assert collision_service.get_trusted_evidence_stats()["active_leases"] == 0

    def test_8_evidence_capacity_exhaustion_when_all_entries_referenced(self):
        with patch.object(config, "MANEUVER_MAX_EVIDENCE_ENTRIES", 1):
            scr = self._setup_mock_conj()
            ev_list = list(scr.events)
            assert len(ev_list) >= 1
            ev1 = [e for e in ev_list if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {25544, 34454}]
            assert len(ev1) == 1
            ctx1, _ = maneuver_service.build_simulation_context(
                25544, BASE_TIME, horizon_hours=4.0, evaluation_reference_time_utc=BASE_TIME, conjunction=ev1[0]
            )
            assert collision_service.get_trusted_evidence_stats()["total_entries"] == 1

            scr2 = self._setup_mock_conj()
            other_evs = [e for e in scr2.events if e.event_id != ev1[0].event_id]
            if other_evs:
                ev2 = other_evs[0]
                t_id = ev2.object_a.norad_cat_id if ev2.object_a.category != SatelliteCategory.DEBRIS else ev2.object_b.norad_cat_id
                with pytest.raises(maneuver_service.ManeuverOverloadError, match="capacity"):
                    maneuver_service.build_simulation_context(
                        t_id, BASE_TIME, horizon_hours=4.0, evaluation_reference_time_utc=BASE_TIME, conjunction=ev2
                    )
            assert collision_service.get_trusted_evidence_stats()["total_entries"] <= 1
            maneuver_service.release_simulation_context(ctx1)

    def test_9_attempted_mutation_of_trusted_evidence(self):
        scr = self._setup_mock_conj()
        ev = [e for e in scr.events if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {25544, 34454}][0]
        orig_sep = ev.minimum_separation_km
        ev.minimum_separation_km = 999.0
        with pytest.raises(InvalidParametersError, match="trusted"):
            maneuver_service.build_simulation_context(
                25544, BASE_TIME, horizon_hours=4.0, evaluation_reference_time_utc=BASE_TIME, conjunction=ev
            )
        ev.minimum_separation_km = orig_sep
        ctx, rec = maneuver_service.build_simulation_context(
            25544, BASE_TIME, horizon_hours=4.0, evaluation_reference_time_utc=BASE_TIME, conjunction=ev
        )
        rec.raw_omm["EPOCH"] = "1999-01-01T00:00:00"
        lw = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput())
        assert lw.integration_status == IntegrationStatus.COMPLETED
        if lw.trajectory_handle is not None:
            lw.trajectory_handle.release()
        maneuver_service.release_simulation_context(ctx)

    def test_10_immutable_numerical_settings_during_configuration_changes(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx_old, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        lw_old_1 = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_old, ManeuverDeltaVInput(along_track_m_s=0.5))
        key_old = maneuver_service._build_baseline_cache_key(ctx_old)

        with (
            patch.object(config, "MANEUVER_MAX_INTEGRATION_STEPS", 50000),
            patch.object(config, "MANEUVER_DOMAIN_MAX_SUBDIVISIONS", 15),
            patch.object(config, "MANEUVER_MAX_INTERNAL_ASSESSMENT_SAMPLES", 50),
            patch.object(config, "MANEUVER_MAX_BATCH_EVAL_SAMPLES", 500),
        ):
            assert maneuver_service._build_baseline_cache_key(ctx_old) == key_old
            lw_old_2 = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_old, ManeuverDeltaVInput(along_track_m_s=0.5))
            assert lw_old_2.baseline_reused_from_cache is True
            assert lw_old_2.model_disagreement.assessment_samples_total == lw_old_1.model_disagreement.assessment_samples_total

            ctx_new, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
            assert ctx_new.context_id != ctx_old.context_id
            assert maneuver_service._build_baseline_cache_key(ctx_new) != key_old
            lw_new = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_new, ManeuverDeltaVInput(along_track_m_s=0.5))
            assert lw_new.baseline_reused_from_cache is False
            assert lw_new.model_disagreement.assessment_samples_total == 49
            assert lw_new.model_disagreement.assessment_samples_total < lw_old_1.model_disagreement.assessment_samples_total
            if lw_new.trajectory_handle is not None:
                lw_new.trajectory_handle.release()

        if lw_old_1.trajectory_handle is not None:
            lw_old_1.trajectory_handle.release()
        if lw_old_2.trajectory_handle is not None:
            lw_old_2.trajectory_handle.release()

    def test_11_rejection_of_released_failed_and_unsuitable_simulation_inputs(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx_fail, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=2.0, max_evaluations=100)
        lw_fail = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_fail, ManeuverDeltaVInput())
        assert lw_fail.integration_status == IntegrationStatus.EVALUATION_BUDGET_EXCEEDED
        assert lw_fail.is_valid_for_candidate_assessment() is False

        ctx_ok, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        lw_ok = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_ok, ManeuverDeltaVInput(along_track_m_s=0.5))
        assert lw_ok.is_valid_for_candidate_assessment() is True
        assert lw_ok.trajectory_handle is not None
        lw_ok.trajectory_handle.release()
        assert lw_ok.is_valid_for_candidate_assessment() is False
        with pytest.raises(InvalidParametersError, match="released"):
            maneuver_service.to_full_simulation_result(lw_ok)

        maneuver_service.release_simulation_context(ctx_ok)
        with pytest.raises(InvalidParametersError, match="released"):
            maneuver_service.simulate_impulsive_maneuver_lightweight(ctx_ok, ManeuverDeltaVInput())

    def test_12_explicit_preservation_of_unresolved_anchored_trajectory_status(self):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        ctx, _ = maneuver_service.build_simulation_context(25544, BASE_TIME, horizon_hours=1.0)
        lw = maneuver_service.simulate_impulsive_maneuver_lightweight(ctx, ManeuverDeltaVInput(along_track_m_s=0.5))
        assert lw.trajectory_handle is not None
        dom_status, pointwise_ok = lw.trajectory_handle.validate_anchored_interval(
            [BASE_TIME, BASE_TIME + timedelta(minutes=30), BASE_TIME + timedelta(minutes=60)]
        )
        assert pointwise_ok is True
        assert dom_status == ContinuousDomainStatus.UNRESOLVED
        lw.trajectory_handle.release()

    def test_13_prioritized_trusted_evidence_retains_top_events_and_restores_on_cache_hit(self):
        with patch.object(config, "MANEUVER_MAX_EVIDENCE_ENTRIES", 1):
            scr = self._setup_mock_conj()
            assert len(scr.events) >= 1
            top_ev = scr.events[0]
            second_ev = top_ev.model_copy(
                update={
                    "event_id": "ev-secondary-lower-priority",
                    "minimum_separation_km": top_ev.minimum_separation_km + 5.0,
                }
            )
            two_events = [top_ev, second_ev]

            collision_service.clear_collision_cache()
            with patch.object(
                collision_service,
                "_run_screening_core",
                return_value=(scr.summary, two_events, True),
            ):
                scr_first = collision_service.screen_collisions(
                    mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                    start_time=BASE_TIME,
                    horizon_hours=4.0,
                    threshold_km=50.0,
                )
                assert scr_first.summary.served_from_cache is False
                resolved_ev, _ = collision_service.resolve_trusted_conjunction_by_id(top_ev.event_id)
                assert resolved_ev.event_id == top_ev.event_id

            # Simulate LRU eviction by an unrelated screening while _result_cache still holds scr_first
            with collision_service._evidence_lock:
                collision_service._trusted_evidence_store.clear()
                collision_service._trusted_evidence_owners.clear()
                collision_service._trusted_evidence_by_event.clear()

            scr_cached = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                start_time=BASE_TIME,
                horizon_hours=4.0,
                threshold_km=50.0,
            )
            assert scr_cached.summary.served_from_cache is True
            restored_ev, _ = collision_service.resolve_trusted_conjunction_by_id(top_ev.event_id)
            assert restored_ev.event_id == top_ev.event_id
