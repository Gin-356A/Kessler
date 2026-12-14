import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pytest

from app.models.collision import ScreeningMode
from app.models.maneuver import (
    ContinuousDomainStatus,
    IntegrationStatus,
    ManeuverDeltaVSummary,
    ManeuverInputFrame,
    ModelDisagreementReport,
    ModelDisagreementStatus,
    NumericalDiagnosticsReport,
    SimulationSuitabilityStatus,
)
from app.models.optimization import (
    CandidateResult,
    CandidateStatus,
    ClosestApproachResult,
    ClosestApproachStatus,
    OptimizationRequest,
    OptimizationSearchProfile,
    OptimizationStatus,
)
from app.services import closest_approach, collision_service, maneuver_service, optimization_service, satellite_service
from app.services.orbit_service import InvalidParametersError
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
def _isolated_opt_env(tmp_path):
    with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(tmp_path / "opt_test.db")):
        optimization_service.release_all_reconstructions()
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        collision_service.ensure_collision_executor()
        maneuver_service.clear_maneuver_cache()
        maneuver_service.reset_concurrency_stats()
        yield
        optimization_service.release_all_reconstructions()
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        collision_service.ensure_collision_executor()
        maneuver_service.clear_maneuver_cache()
        maneuver_service.reset_concurrency_stats()


class TestClosestApproachAnalyticalFixtures:
    def test_constant_velocity_known_minimum(self):
        t_true = 1234.567
        d_true = 2.5

        def p_eval(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            pos = np.column_stack((np.full_like(offs, 7000.0), (offs - t_true) * 7.5, np.zeros_like(offs)))
            vel = np.column_stack((np.zeros_like(offs), np.full_like(offs, 7.5), np.zeros_like(offs)))
            return pos, vel

        def s_eval(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            pos = np.column_stack((np.full_like(offs, 7000.0 + d_true), (t_true - offs) * 7.5, np.zeros_like(offs)))
            vel = np.column_stack((np.zeros_like(offs), np.full_like(offs, -7.5), np.zeros_like(offs)))
            return pos, vel, np.ones(len(ts), dtype=bool)

        res = closest_approach.find_closest_approach(
            p_eval,
            s_eval,
            BASE_TIME,
            BASE_TIME + timedelta(seconds=3600.0),
            interval_accel_bound_km_s2=0.0,
        )
        assert res.status == ClosestApproachStatus.CONVERGED
        assert abs(res.tca_elapsed_seconds - t_true) <= 0.01
        assert abs(res.minimum_separation_km - d_true) <= 0.001
        assert abs(res.relative_speed_km_s - 15.0) <= 1e-6
        assert res.is_global_minimum is True

    def test_boundary_minima_start_and_end(self):
        def p_eval(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            pos = np.column_stack((np.full_like(offs, 7000.0), offs * 1.0, np.zeros_like(offs)))
            vel = np.column_stack((np.zeros_like(offs), np.full_like(offs, 1.0), np.zeros_like(offs)))
            return pos, vel

        def s_eval_start(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            pos = np.column_stack((np.full_like(offs, 7005.0), -offs * 1.0, np.zeros_like(offs)))
            vel = np.column_stack((np.zeros_like(offs), np.full_like(offs, -1.0), np.zeros_like(offs)))
            return pos, vel, np.ones(len(ts), dtype=bool)

        res_start = closest_approach.find_closest_approach(
            p_eval, s_eval_start, BASE_TIME, BASE_TIME + timedelta(seconds=600.0)
        )
        assert res_start.status == ClosestApproachStatus.BOUNDARY_MINIMUM
        assert res_start.tca_elapsed_seconds <= 0.01
        assert abs(res_start.minimum_separation_km - 5.0) <= 0.001

        def s_eval_end(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            pos = np.column_stack((np.full_like(offs, 7005.0), (1200.0 - offs) * 1.0, np.zeros_like(offs)))
            vel = np.column_stack((np.zeros_like(offs), np.full_like(offs, -1.0), np.zeros_like(offs)))
            return pos, vel, np.ones(len(ts), dtype=bool)

        res_end = closest_approach.find_closest_approach(
            p_eval, s_eval_end, BASE_TIME, BASE_TIME + timedelta(seconds=600.0)
        )
        assert res_end.status == ClosestApproachStatus.BOUNDARY_MINIMUM
        assert abs(res_end.tca_elapsed_seconds - 600.0) <= 0.01
        assert abs(res_end.minimum_separation_km - 5.0) <= 0.001

    def test_zero_velocity_and_flat_minimum(self):
        def p_eval(ts):
            n = len(ts)
            return np.tile([7000.0, 0.0, 0.0], (n, 1)), np.zeros((n, 3))

        def s_eval(ts):
            n = len(ts)
            return np.tile([7003.0, 4.0, 0.0], (n, 1)), np.zeros((n, 3)), np.ones(n, dtype=bool)

        res = closest_approach.find_closest_approach(
            p_eval, s_eval, BASE_TIME, BASE_TIME + timedelta(seconds=600.0)
        )
        assert abs(res.minimum_separation_km - 5.0) <= 1e-6
        assert res.relative_speed_km_s == 0.0
        assert res.is_global_minimum is False

    def test_multiple_minima_and_narrow_minimum(self):
        w = 2.0 * math.pi / 600.0

        def p_eval(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            x = 10.0 + 4.0 * np.cos(w * offs) + 0.001 * (offs - 450.0)
            vx = -4.0 * w * np.sin(w * offs) + 0.001
            pos = np.column_stack((x, np.zeros_like(offs), np.zeros_like(offs)))
            vel = np.column_stack((vx, np.zeros_like(offs), np.zeros_like(offs)))
            return pos, vel

        def s_eval(ts):
            n = len(ts)
            return np.zeros((n, 3)), np.zeros((n, 3)), np.ones(n, dtype=bool)

        res = closest_approach.find_closest_approach(
            p_eval, s_eval, BASE_TIME, BASE_TIME + timedelta(seconds=1000.0), initial_scan_points=200
        )
        assert res.status == ClosestApproachStatus.MULTIPLE_MINIMA
        assert res.all_minima_count >= 2
        assert res.is_global_minimum is False

        def p_narrow(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            u = offs - 500.123
            y = 1.0 + 0.5 * u * u
            vy = u
            pos = np.column_stack((np.full_like(offs, 7000.0), y, np.zeros_like(offs)))
            vel = np.column_stack((np.zeros_like(offs), vy, np.zeros_like(offs)))
            return pos, vel

        def s_narrow(ts):
            n = len(ts)
            return np.tile([7000.0, 0.0, 0.0], (n, 1)), np.zeros((n, 3)), np.ones(n, dtype=bool)

        res_narrow = closest_approach.find_closest_approach(
            p_narrow,
            s_narrow,
            BASE_TIME,
            BASE_TIME + timedelta(seconds=1000.0),
            initial_scan_points=250,
            interval_accel_bound_km_s2=1.5,
        )
        assert abs(res_narrow.tca_elapsed_seconds - 500.123) <= 0.01
        assert abs(res_narrow.minimum_separation_km - 1.0) <= 0.001

    def test_exhausted_budget_and_propagation_failed(self):
        def p_eval(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            return np.column_stack((np.full_like(offs, 7000.0), offs - 500.0, np.zeros_like(offs))), np.tile(
                [0.0, 1.0, 0.0], (len(ts), 1)
            )

        def s_eval(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            return (
                np.column_stack((np.full_like(offs, 7001.0), 500.0 - offs, np.zeros_like(offs))),
                np.tile([0.0, -1.0, 0.0], (len(ts), 1)),
                np.ones(len(ts), dtype=bool),
            )

        res_unres = closest_approach.find_closest_approach(
            p_eval,
            s_eval,
            BASE_TIME,
            BASE_TIME + timedelta(seconds=1000.0),
            initial_scan_points=20,
            max_function_evaluations=42,
        )
        assert res_unres.status == ClosestApproachStatus.UNRESOLVED
        assert res_unres.function_evaluations <= 42
        assert res_unres.has_unresolved_coverage is True

        res_init_unres = closest_approach.find_closest_approach(
            p_eval,
            s_eval,
            BASE_TIME,
            BASE_TIME + timedelta(seconds=1000.0),
            initial_scan_points=20,
            max_function_evaluations=4,
        )
        assert res_init_unres.status == ClosestApproachStatus.UNRESOLVED
        assert res_init_unres.function_evaluations == 0

        def s_fail(ts):
            n = len(ts)
            return np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, dtype=bool)

        res_fail = closest_approach.find_closest_approach(
            p_eval, s_fail, BASE_TIME, BASE_TIME + timedelta(seconds=1000.0)
        )
        assert res_fail.status == ClosestApproachStatus.PROPAGATION_FAILED
        assert res_fail.minimum_separation_km is None

    def test_hidden_narrow_minimum_invalid_interior_and_burn_boundary(self):
        t_hidden = 525.0

        def p_hidden(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            dip = 9.5 * np.exp(-((offs - t_hidden) ** 2) / (2.0 * 12.0 * 12.0))
            pos = np.column_stack((10.0 - dip, np.zeros_like(offs), np.zeros_like(offs)))
            vel = np.column_stack((np.zeros_like(offs), np.zeros_like(offs), np.zeros_like(offs)))
            return pos, vel

        def s_zero(ts):
            n = len(ts)
            return np.zeros((n, 3)), np.zeros((n, 3)), np.ones(n, dtype=bool)

        res_hidden = closest_approach.find_closest_approach(
            p_hidden,
            s_zero,
            BASE_TIME,
            BASE_TIME + timedelta(seconds=1000.0),
            initial_scan_points=11,
            interval_accel_bound_km_s2=0.1,
            max_subdivisions=50,
        )
        assert res_hidden.subdivisions_performed > 0
        assert res_hidden.minimum_separation_km is not None
        assert res_hidden.minimum_separation_km < 1.0

        def s_invalid_mid(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            mask = np.abs(offs - 500.0) > 100.0
            pos = np.column_stack((np.full_like(offs, 7005.0), np.zeros_like(offs), np.zeros_like(offs)))
            vel = np.zeros((len(ts), 3), dtype=np.float64)
            return pos, vel, mask

        res_inv = closest_approach.find_closest_approach(
            p_hidden,
            s_invalid_mid,
            BASE_TIME,
            BASE_TIME + timedelta(seconds=1000.0),
            target_separation_km=3.0,
        )
        assert res_inv.has_invalid_coverage is True
        assert res_inv.status == ClosestApproachStatus.UNRESOLVED

        burn_dt = BASE_TIME + timedelta(seconds=333.33)

        def p_burn(ts):
            offs = np.array([(dt - BASE_TIME).total_seconds() for dt in ts], dtype=np.float64)
            y = np.abs(offs - 333.33) * 0.1 + 2.0
            return np.column_stack((np.full_like(offs, 7000.0), y, np.zeros_like(offs))), np.zeros((len(ts), 3))

        res_burn = closest_approach.find_closest_approach(
            p_burn,
            lambda ts: (np.tile([7000.0, 0.0, 0.0], (len(ts), 1)), np.zeros((len(ts), 3)), np.ones(len(ts), dtype=bool)),
            BASE_TIME,
            BASE_TIME + timedelta(seconds=1000.0),
            initial_scan_points=15,
            required_boundary_times_utc=[burn_dt],
        )
        assert abs(res_burn.tca_elapsed_seconds - 333.33) <= 0.01
        assert abs(res_burn.minimum_separation_km - 2.0) <= 0.001


class TestOptimizationOrchestration:
    def _setup_encounter(self, sep_km: float = 1.0):
        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            satellite_service.get_all_satellites()

        tca_off = 3600.0
        tca_dt = BASE_TIME + timedelta(seconds=tca_off)

        recs_all = sorted(
            satellite_service.get_all_satellites()[0],
            key=lambda r: (r.norad_cat_id, r.category.value),
        )
        iss_rec = [r for r in recs_all if r.norad_cat_id == 25544][0]
        from app.services import orbit_service

        iss_at_tca = orbit_service.propagate_batch([iss_rec], [tca_dt])
        p_iss_tca = iss_at_tca.positions_km[0, 0]
        v_iss_tca = iss_at_tca.velocities_km_s[0, 0]

        def conj_eval(obj_idx, timestamps):
            n_t = len(timestamps)
            rec = recs_all[obj_idx]
            if rec.norad_cat_id == 25544:
                b = orbit_service.propagate_batch([iss_rec], timestamps)
                return b.positions_km[0], b.velocities_km_s[0], b.validity_mask[0]
            if rec.norad_cat_id == 34454:
                pos = np.zeros((n_t, 3), dtype=np.float64)
                vel = np.zeros((n_t, 3), dtype=np.float64)
                r_hat = p_iss_tca / np.linalg.norm(p_iss_tca)
                v_sec = -v_iss_tca
                for ti, dt in enumerate(timestamps):
                    dt_s = (dt - tca_dt).total_seconds()
                    pos[ti] = p_iss_tca + sep_km * r_hat + dt_s * v_sec
                    vel[ti] = v_sec
                return pos, vel, np.ones(n_t, dtype=bool)
            pos = np.full((n_t, 3), 25000.0 + obj_idx * 1000.0, dtype=np.float64)
            vel = np.tile([0.0, 3.0, 0.0], (n_t, 1))
            return pos, vel, np.ones(n_t, dtype=bool)

        scr = collision_service.screen_collisions(
            mode=ScreeningMode.SATELLITES_VS_DEBRIS,
            start_time=BASE_TIME,
            horizon_hours=4.0,
            threshold_km=50.0,
            evaluator=conj_eval,
        )
        ev = [e for e in scr.events if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {25544, 34454}][0]
        return scr, ev, conj_eval, recs_all

    def _make_patched_prop(self, orig_prop, deb_idx, conj_eval):
        from app.models.orbit import BatchPropagationResult
        from app.models.satellite import SatelliteCategory

        def patched_prop(records, timestamps):
            if len(records) == 1 and records[0].norad_cat_id == 34454:
                p, v, m = conj_eval(deb_idx, timestamps)
                return BatchPropagationResult(
                    norad_ids=[34454],
                    object_names=[records[0].object_name],
                    categories=[SatelliteCategory.DEBRIS],
                    timestamps_utc=list(timestamps),
                    positions_km=p[None, :, :],
                    velocities_km_s=v[None, :, :],
                    validity_mask=m[None, :],
                    warnings=[],
                )
            return orig_prop(records, timestamps)

        return patched_prop

    def test_optimization_end_to_end_pareto_reconstruction_and_cleanup(self):
        scr, ev, conj_eval, recs_all = self._setup_encounter(sep_km=1.0)
        deb_idx = [i for i, r in enumerate(recs_all) if r.norad_cat_id == 34454][0]
        patched_prop = self._make_patched_prop(optimization_service.orbit_service.propagate_batch, deb_idx, conj_eval)

        req = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=30),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            search_profile=OptimizationSearchProfile.DEFAULT,
            max_candidates=18,
            max_wall_clock_seconds=30.0,
        )

        with patch.object(optimization_service.orbit_service, "propagate_batch", side_effect=patched_prop):
            res = optimization_service.optimize_avoidance_maneuver(
                req,
                ev,
                conjunction_screening_completeness=scr.summary.completeness,
                evaluation_reference_time_utc=BASE_TIME,
            )

        assert res.status == OptimizationStatus.SUITABLE_CANDIDATES_FOUND
        assert res.candidates_evaluated >= 12
        assert res.candidates_suitable >= 1
        assert res.candidates_pareto_optimal >= 1
        assert res.selected_min_dv is not None
        assert res.selected_max_separation is not None
        assert res.selected_balanced is not None
        assert res.selected_min_dv.post_maneuver_closest_approach.minimum_separation_km >= 3.0
        assert len({c.burn_time_utc for c in res.all_candidates}) == 3
        assert any(
            abs(c.delta_v.radial_m_s) > 1e-6 and abs(c.delta_v.along_track_m_s) > 1e-6
            for c in res.all_candidates
        )
        assert all(c.not_yet_secondary_screened is True for c in res.all_candidates)
        assert all(f.not_yet_secondary_screened is True for f in res.finalist_reconstructions)
        assert len(res.finalist_reconstructions) >= 1

        json.dumps(res.model_dump(mode="json"), allow_nan=False)

        stats = maneuver_service.get_resource_stats()
        assert stats["temporary_reserved_bytes"] == 0
        assert stats["retained_solution_refs"] == 0

        f_rec = res.finalist_reconstructions[0]
        maneuver_service.clear_maneuver_cache()
        collision_service.clear_collision_cache()
        satellite_service.reset_cache()

        with patch.object(optimization_service.orbit_service, "propagate_batch", side_effect=patched_prop):
            reconstructed = optimization_service.reconstruct_finalist_trajectory(
                f_rec,
                evaluation_timestamps_utc=[f_rec.post_maneuver_closest_approach.tca_utc],
            )
        assert reconstructed.separation_diff_vs_original_km is not None
        assert reconstructed.separation_diff_vs_original_km <= 1e-3
        assert reconstructed.tca_diff_vs_original_seconds is not None
        assert reconstructed.tca_diff_vs_original_seconds <= 0.02
        assert reconstructed.not_yet_secondary_screened is True

        optimization_service.release_finalist_reconstruction(f_rec)
        with pytest.raises(InvalidParametersError, match="released"):
            optimization_service.reconstruct_finalist_trajectory(f_rec)

        expired = f_rec.model_copy(update={"expires_at_utc": BASE_TIME})
        with pytest.raises(InvalidParametersError, match="expired"):
            optimization_service.reconstruct_finalist_trajectory(expired)

        optimization_service.release_all_reconstructions()
        ev_stats = collision_service.get_trusted_evidence_stats()
        assert ev_stats["active_leases"] == 0

    def test_no_maneuver_needed_and_validation_errors(self):
        scr, ev, conj_eval, recs_all = self._setup_encounter(sep_km=15.0)
        deb_idx = [i for i, r in enumerate(recs_all) if r.norad_cat_id == 34454][0]
        patched_prop = self._make_patched_prop(optimization_service.orbit_service.propagate_batch, deb_idx, conj_eval)

        req_ok = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=10),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=5.0,
        )
        with patch.object(optimization_service.orbit_service, "propagate_batch", side_effect=patched_prop):
            res_noneed = optimization_service.optimize_avoidance_maneuver(
                req_ok, ev, evaluation_reference_time_utc=BASE_TIME
            )
        assert res_noneed.status == OptimizationStatus.NO_MANEUVER_NEEDED
        assert res_noneed.candidates_evaluated == 0

        req_bad_burn = req_ok.model_copy(update={"burn_window_end_utc": ev.tca_utc + timedelta(minutes=1)})
        with pytest.raises(InvalidParametersError):
            optimization_service.optimize_avoidance_maneuver(
                req_bad_burn, ev, evaluation_reference_time_utc=BASE_TIME
            )

        req_bad_dv = req_ok.model_copy(update={"max_delta_v_m_s": 500.0})
        with pytest.raises(InvalidParametersError):
            optimization_service.optimize_avoidance_maneuver(
                req_bad_dv, ev, evaluation_reference_time_utc=BASE_TIME
            )

        assert maneuver_service.get_resource_stats()["retained_solution_refs"] == 0
        assert collision_service.get_trusted_evidence_stats()["active_leases"] == 0

    def test_no_suitable_candidate_and_partial_search_with_suitable(self):
        scr, ev, conj_eval, recs_all = self._setup_encounter(sep_km=0.5)
        deb_idx = [i for i, r in enumerate(recs_all) if r.norad_cat_id == 34454][0]
        patched_prop = self._make_patched_prop(optimization_service.orbit_service.propagate_batch, deb_idx, conj_eval)

        req_impossible = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=10),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.1,
            max_delta_v_m_s=0.2,
            target_separation_km=50.0,
            max_candidates=12,
        )
        with patch.object(optimization_service.orbit_service, "propagate_batch", side_effect=patched_prop):
            res_nosuit = optimization_service.optimize_avoidance_maneuver(
                req_impossible, ev, evaluation_reference_time_utc=BASE_TIME
            )
        assert res_nosuit.status == OptimizationStatus.NO_SUITABLE_CANDIDATE
        assert res_nosuit.selected_min_dv is None
        assert res_nosuit.selected_below_target is not None
        assert res_nosuit.candidates_evaluated == 12

        req_partial = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=30),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            max_candidates=18,
            max_total_numerical_evaluations=100,
        )
        with patch.object(optimization_service.orbit_service, "propagate_batch", side_effect=patched_prop):
            res_partial = optimization_service.optimize_avoidance_maneuver(
                req_partial, ev, evaluation_reference_time_utc=BASE_TIME
            )
        assert res_partial.status == OptimizationStatus.PARTIAL_SEARCH
        assert res_partial.global_budget_exhausted is True

    def test_suitability_exclusion_and_pareto_predicate(self):
        dv_sum = ManeuverDeltaVSummary(
            input_frame=ManeuverInputFrame.RTN,
            radial_m_s=0.0,
            along_track_m_s=1.0,
            cross_track_m_s=0.0,
            gcrs_x_m_s=1.0,
            gcrs_y_m_s=0.0,
            gcrs_z_m_s=0.0,
            gcrs_vx_km_s=0.001,
            gcrs_vy_km_s=0.0,
            gcrs_vz_km_s=0.0,
            magnitude_m_s=1.0,
            magnitude_km_s=0.001,
        )
        ca_high = ClosestApproachResult(
            tca_utc=BASE_TIME,
            tca_elapsed_seconds=100.0,
            minimum_separation_km=20.0,
            relative_speed_km_s=10.0,
            status=ClosestApproachStatus.CONVERGED,
            refinement_iterations=5,
            function_evaluations=100,
        )
        ca_mid = ca_high.model_copy(update={"minimum_separation_km": 12.0})
        c_req_val = CandidateResult(
            candidate_id="req_val",
            burn_time_utc=BASE_TIME,
            delta_v=dv_sum,
            post_maneuver_closest_approach=ca_high,
            nominal_reference_separation_km=1.0,
            separation_improvement_km=19.0,
            separation_improvement_fraction=19.0,
            integration_status=IntegrationStatus.COMPLETED,
            continuous_domain_status=ContinuousDomainStatus.VALID,
            suitability_status=SimulationSuitabilityStatus.REQUIRES_ADDITIONAL_VALIDATION,
            candidate_status=CandidateStatus.REQUIRES_ADDITIONAL_VALIDATION,
            function_evaluations=100,
            computation_time_seconds=0.1,
        )
        c_suit = c_req_val.model_copy(
            update={
                "candidate_id": "suit_ok",
                "post_maneuver_closest_approach": ca_mid,
                "separation_improvement_km": 11.0,
                "suitability_status": SimulationSuitabilityStatus.SUITABLE_FOR_FURTHER_ASSESSMENT,
                "candidate_status": CandidateStatus.SUITABLE_TARGET_MET,
            }
        )
        assert optimization_service._is_suitable_candidate(c_req_val) is False
        assert optimization_service._is_suitable_candidate(c_suit) is True
        p_ids, p_entries = optimization_service._compute_pareto_frontier([c_req_val, c_suit])
        assert p_ids == {"suit_ok"}
        assert len(p_entries) == 1

    def test_concurrent_optimization_and_cleanup(self):
        scr, ev, conj_eval, recs_all = self._setup_encounter(sep_km=1.0)
        deb_idx = [i for i, r in enumerate(recs_all) if r.norad_cat_id == 34454][0]
        patched_prop = self._make_patched_prop(optimization_service.orbit_service.propagate_batch, deb_idx, conj_eval)

        req = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=15),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=4.0,
            target_separation_km=3.0,
            max_candidates=12,
        )

        with patch.object(optimization_service.orbit_service, "propagate_batch", side_effect=patched_prop):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(
                    optimization_service.optimize_avoidance_maneuver,
                    req,
                    ev,
                    scr.summary.completeness,
                    BASE_TIME,
                )
                f2 = pool.submit(
                    optimization_service.optimize_avoidance_maneuver,
                    req,
                    ev,
                    scr.summary.completeness,
                    BASE_TIME,
                )
                r1 = f1.result(timeout=30.0)
                r2 = f2.result(timeout=30.0)

        assert r1.candidates_evaluated == 12
        assert r2.candidates_evaluated == 12
        optimization_service.release_all_reconstructions()
        assert maneuver_service.get_resource_stats()["retained_solution_refs"] == 0
        assert maneuver_service.get_resource_stats()["temporary_reserved_bytes"] == 0
        assert collision_service.get_trusted_evidence_stats()["active_leases"] == 0

    def test_cross_burn_inconsistency_exclusion(self):
        from app import config

        scr, ev, conj_eval, recs_all = self._setup_encounter(sep_km=1.0)
        deb_idx = [i for i, r in enumerate(recs_all) if r.norad_cat_id == 34454][0]
        patched_prop = self._make_patched_prop(optimization_service.orbit_service.propagate_batch, deb_idx, conj_eval)

        req = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=30),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            max_candidates=12,
        )
        with (
            patch.object(config, "OPTIMIZATION_CROSS_BURN_POS_TOL_KM", 1e-14),
            patch.object(optimization_service.orbit_service, "propagate_batch", side_effect=patched_prop),
        ):
            res = optimization_service.optimize_avoidance_maneuver(
                req, ev, scr.summary.completeness, BASE_TIME
            )
        assert any(not b.consistent for b in res.nominal_reference.burn_time_consistency)
        inconsistent_cands = [c for c in res.all_candidates if not c.nominal_consistency_passed]
        assert len(inconsistent_cands) >= 1
        assert all(c.candidate_status == CandidateStatus.REQUIRES_ADDITIONAL_VALIDATION for c in inconsistent_cands)
        assert all(not c.is_pareto_optimal for c in inconsistent_cands)

    def test_cross_burn_zero_impulse_continuity_both_dynamics(self):
        from app.models.maneuver import DynamicsModelType

        scr, ev, conj_eval, recs_all = self._setup_encounter(sep_km=1.0)
        deb_idx = [i for i, r in enumerate(recs_all) if r.norad_cat_id == 34454][0]
        patched_prop = self._make_patched_prop(optimization_service.orbit_service.propagate_batch, deb_idx, conj_eval)

        req = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=30),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            max_candidates=12,
        )
        for dyn in (DynamicsModelType.CENTRAL_PLUS_J2, DynamicsModelType.CENTRAL_GRAVITY_ONLY):
            with patch.object(optimization_service.orbit_service, "propagate_batch", side_effect=patched_prop):
                res = optimization_service.optimize_avoidance_maneuver(
                    req, ev, scr.summary.completeness, BASE_TIME, dynamics_model=dyn
                )
            assert len(res.nominal_reference.burn_time_consistency) >= 2
            assert all(b.consistent for b in res.nominal_reference.burn_time_consistency)
            assert res.nominal_reference.cross_burn_max_position_disagreement_km < 1e-6
            assert res.nominal_reference.cross_burn_max_separation_disagreement_km < 1e-6
            assert all(b.position_diff_at_burn_km == 0.0 for b in res.nominal_reference.burn_time_consistency)
