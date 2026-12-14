import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.collision import ScreeningCompleteness, ScreeningMode
from app.models.maneuver import (
    ContinuousDomainStatus,
    IntegrationStatus,
    SimulationSuitabilityStatus,
)
from app.models.optimization import (
    CandidateStatus,
    ClosestApproachResult,
    ClosestApproachStatus,
    OptimizationRequest,
    OptimizationStatus,
)
from app.models.orbit import BatchPropagationResult
from app.models.risk import RiskLevel
from app.models.satellite import SatelliteCategory
from app.models.secondary_screening import (
    EncounterAssociationStatus,
    FinalAssessmentStatus,
    FinalManeuverAssessmentRequest,
    SecondaryScreeningRequest,
)
from app.services import (
    collision_service,
    maneuver_service,
    optimization_service,
    orbit_service,
    satellite_service,
    secondary_screening_service,
)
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
def _isolated_sec_env(tmp_path):
    with patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(tmp_path / "sec_test.db")):
        collision_service.ensure_collision_executor()
        secondary_screening_service.ensure_secondary_screening_ready()
        secondary_screening_service.clear_secondary_screening_cache()
        secondary_screening_service.release_all_public_results()
        optimization_service.release_all_reconstructions()
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        maneuver_service.clear_maneuver_cache()
        maneuver_service.reset_concurrency_stats()
        yield
        secondary_screening_service.clear_secondary_screening_cache()
        secondary_screening_service.release_all_public_results()
        optimization_service.release_all_reconstructions()
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        maneuver_service.clear_maneuver_cache()
        maneuver_service.reset_concurrency_stats()


def _setup_synthetic_catalog_encounter(
    orig_sep_km: float = 1.0,
    introduce_conflict_on_44713: bool = False,
    worsen_44713: bool = False,
):
    with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
        satellite_service.get_all_satellites()

    tca_off = 3600.0
    tca_dt = BASE_TIME + timedelta(seconds=tca_off)
    recs_all = sorted(
        satellite_service.get_all_satellites()[0],
        key=lambda r: (r.norad_cat_id, r.category.value),
    )
    iss_rec = [r for r in recs_all if r.norad_cat_id == 25544][0]
    iss_at_tca = orbit_service.propagate_batch([iss_rec], [tca_dt])
    p_iss_tca = iss_at_tca.positions_km[0, 0]
    v_iss_tca = iss_at_tca.velocities_km_s[0, 0]

    def _batch_override(records, timestamps):
        n_r = len(records)
        n_t = len(timestamps)
        pos = np.zeros((n_r, n_t, 3), dtype=np.float64)
        vel = np.zeros((n_r, n_t, 3), dtype=np.float64)
        mask = np.ones((n_r, n_t), dtype=bool)
        r_hat = p_iss_tca / np.linalg.norm(p_iss_tca)
        for ri, rec in enumerate(records):
            if rec.norad_cat_id == 25544:
                b = orbit_service.propagate_batch([iss_rec], timestamps) if False else None
                pos[ri] = np.nan
            elif rec.norad_cat_id == 34454:
                v_sec = -v_iss_tca
                for ti, dt in enumerate(timestamps):
                    dt_s = (dt - tca_dt).total_seconds()
                    pos[ri, ti] = p_iss_tca + orig_sep_km * r_hat + dt_s * v_sec
                    vel[ri, ti] = v_sec
            elif rec.norad_cat_id == 44713 and (introduce_conflict_on_44713 or worsen_44713):
                t_sec_tca = BASE_TIME + timedelta(seconds=5400.0)
                iss_at_5400 = orig_prop([iss_rec], [t_sec_tca])
                p_5400 = iss_at_5400.positions_km[0, 0]
                v_5400 = iss_at_5400.velocities_km_s[0, 0]
                r_hat2 = p_5400 / np.linalg.norm(p_5400)
                offset_km = 20.0 if introduce_conflict_on_44713 else 3.0
                for ti, dt in enumerate(timestamps):
                    dt_s = (dt - t_sec_tca).total_seconds()
                    pos[ri, ti] = p_5400 + offset_km * r_hat2 + dt_s * (-v_5400)
                    vel[ri, ti] = -v_5400
            else:
                for ti in range(n_t):
                    pos[ri, ti] = np.array([25000.0 + rec.norad_cat_id, 0.0, 0.0])
                    vel[ri, ti] = np.array([0.0, 3.0, 0.0])
        return BatchPropagationResult(
            norad_ids=[r.norad_cat_id for r in records],
            object_names=[r.object_name for r in records],
            categories=[r.category for r in records],
            timestamps_utc=list(timestamps),
            positions_km=pos,
            velocities_km_s=vel,
            validity_mask=mask,
            warnings=[],
        )

    orig_prop = orbit_service.propagate_batch

    def patched_prop(records, timestamps):
        if len(records) == 1 and records[0].norad_cat_id == 25544:
            return orig_prop(records, timestamps)
        res_b = _batch_override(records, timestamps)
        for ri, rec in enumerate(records):
            if rec.norad_cat_id == 25544:
                b255 = orig_prop([rec], timestamps)
                res_b.positions_km[ri] = b255.positions_km[0]
                res_b.velocities_km_s[ri] = b255.velocities_km_s[0]
                res_b.validity_mask[ri] = b255.validity_mask[0]
        return res_b

    def conj_eval(obj_idx, timestamps):
        rec = recs_all[obj_idx]
        b = patched_prop([rec], timestamps)
        return b.positions_km[0], b.velocities_km_s[0], b.validity_mask[0]

    scr = collision_service.screen_collisions(
        mode=ScreeningMode.SATELLITES_VS_DEBRIS,
        start_time=BASE_TIME,
        horizon_hours=4.0,
        threshold_km=50.0,
        evaluator=conj_eval,
    )
    ev = [e for e in scr.events if {e.object_a.norad_cat_id, e.object_b.norad_cat_id} == {25544, 34454}][0]
    return scr, ev, patched_prop, recs_all


class TestSecondaryScreeningAndCatalogOwnership:
    def test_catalog_snapshot_recovery_after_refresh_and_cache_clear(self):
        scr, ev, patched_prop, _ = _setup_synthetic_catalog_encounter(orig_sep_km=1.0)
        req = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=20),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            max_candidates=12,
        )
        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            opt_res = optimization_service.optimize_avoidance_maneuver(
                req, ev, scr.summary.completeness, BASE_TIME
            )
        assert opt_res.status == OptimizationStatus.SUITABLE_CANDIDATES_FOUND
        f_rec = opt_res.finalist_reconstructions[0]

        collision_service.clear_collision_cache()
        maneuver_service.clear_maneuver_cache()
        satellite_service.reset_cache()

        snap = collision_service.get_catalog_snapshot(f_rec.dataset_id, f_rec.dataset_metadata_digest)
        assert snap is not None
        assert len(snap.materialize_records()) > 0

        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            sec_res = secondary_screening_service.screen_finalist_secondary_conjunctions(
                SecondaryScreeningRequest(
                    finalist_ref_id=f_rec.reconstruction_id,
                    screening_horizon_hours=4.0,
                    secondary_threshold_km=15.0,
                    min_secondary_separation_km=3.0,
                    target_original_separation_km=3.0,
                )
            )
        assert sec_res.final_status == FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS
        assert sec_res.completeness == ScreeningCompleteness.COMPLETE
        assert sec_res.coverage.eligible_objects == sec_res.coverage.objects_considered - 1
        assert sec_res.not_yet_secondary_screened is False
        json.dumps(sec_res.model_dump(mode="json"), allow_nan=False)

        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            sec_cached = secondary_screening_service.screen_finalist_secondary_conjunctions(
                SecondaryScreeningRequest(
                    finalist_ref_id=f_rec.reconstruction_id,
                    screening_horizon_hours=4.0,
                    secondary_threshold_km=15.0,
                    min_secondary_separation_km=3.0,
                    target_original_separation_km=3.0,
                )
            )
        assert sec_cached.coverage.served_from_cache is True

    def test_secondary_conflict_and_alternative_candidate_selection(self):
        scr, ev, patched_prop, _ = _setup_synthetic_catalog_encounter(
            orig_sep_km=1.0, introduce_conflict_on_44713=True
        )
        req = FinalManeuverAssessmentRequest(
            conjunction_event_id=ev.event_id,
            target_norad_id=25544,
            secondary_norad_id=34454,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=20),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            secondary_threshold_km=25.0,
            min_secondary_separation_km=22.0,
            max_candidates=12,
            max_finalists_to_screen=3,
        )
        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            assess_res = secondary_screening_service.assess_maneuver_end_to_end(
                req, conjunction=ev, screening_completeness=scr.summary.completeness, evaluation_reference_time_utc=BASE_TIME
            )
        assert assess_res.final_status in {
            FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS,
            FinalAssessmentStatus.SCREENED_CANDIDATE_SECONDARY_CONFLICT,
        }
        assert len(assess_res.evaluated_finalist_outcomes) >= 1
        json.dumps(assess_res.model_dump(mode="json"), allow_nan=False)

    def test_validation_required_unsuitable_and_incomplete_precedence(self):
        scr, ev, patched_prop, _ = _setup_synthetic_catalog_encounter(orig_sep_km=1.0)
        req = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=20),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            max_candidates=12,
        )
        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            opt_res = optimization_service.optimize_avoidance_maneuver(
                req, ev, scr.summary.completeness, BASE_TIME
            )
        f_rec = opt_res.finalist_reconstructions[0]

        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            inc_res = secondary_screening_service.screen_finalist_secondary_conjunctions(
                SecondaryScreeningRequest(
                    finalist_ref_id=f_rec.reconstruction_id,
                    screening_horizon_hours=12.0,
                    secondary_threshold_km=15.0,
                    min_secondary_separation_km=3.0,
                )
            )
        assert inc_res.final_status == FinalAssessmentStatus.INCOMPLETE_SECONDARY_SCREENING
        assert inc_res.completeness == ScreeningCompleteness.PARTIAL

        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            smaller_thr_res = secondary_screening_service.screen_finalist_secondary_conjunctions(
                SecondaryScreeningRequest(
                    finalist_ref_id=f_rec.reconstruction_id,
                    screening_horizon_hours=4.0,
                    secondary_threshold_km=2.0,
                    min_secondary_separation_km=5.0,
                )
            )
        assert smaller_thr_res.effective_detection_threshold_km >= 5.0
        assert smaller_thr_res.reconstruction_consistency_passed is True

        optimization_service.release_finalist_reconstruction(f_rec)
        with pytest.raises(InvalidParametersError, match="released"):
            secondary_screening_service.screen_finalist_secondary_conjunctions(
                SecondaryScreeningRequest(
                    finalist_ref_id=f_rec.reconstruction_id,
                    screening_horizon_hours=4.0,
                )
            )


class TestPublicFastAPIIntegration:
    @patch.object(orbit_service, "KESSLER_DEMO_REFERENCE_TIME", BASE_TIME)
    def test_all_step4_endpoints_openapi_errors_and_cleanup(self):
        scr, ev, patched_prop, _ = _setup_synthetic_catalog_encounter(orig_sep_km=1.0)
        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            with TestClient(app) as client:
                schema = client.get("/openapi.json").json()
                assert "/api/risk/assess" in schema["paths"]
                assert "/api/maneuvers/simulate" in schema["paths"]
                assert "/api/maneuvers/optimize" in schema["paths"]
                assert "/api/maneuvers/secondary-screen" in schema["paths"]
                assert "/api/maneuvers/assess" in schema["paths"]
                assert "/api/maneuvers/results/{result_id}" in schema["paths"]

                r_risk = client.post(
                    "/api/risk/assess",
                    json={"conjunction_event_ids": [ev.event_id], "reference_time_utc": BASE_TIME.isoformat()},
                )
                assert r_risk.status_code == 200
                assert r_risk.json()["summary"]["total_assessed"] == 1

                r_risk_404 = client.post("/api/risk/assess", json={"conjunction_event_ids": ["unknown-id"]})
                assert r_risk_404.status_code == 404

                r_sim = client.post(
                    "/api/maneuvers/simulate",
                    json={
                        "conjunction_event_id": ev.event_id,
                        "target_norad_id": 25544,
                        "maneuver_time_utc": BASE_TIME.isoformat(),
                        "horizon_hours": 4.0,
                        "delta_v": {"along_track_m_s": 2.0},
                        "evaluation_reference_time_utc": BASE_TIME.isoformat(),
                    },
                )
                assert r_sim.status_code == 200
                assert r_sim.json()["integration_status"] == "completed"

                r_opt = client.post(
                    "/api/maneuvers/optimize",
                    json={
                        "conjunction_event_id": ev.event_id,
                        "target_norad_id": 25544,
                        "secondary_norad_id": 34454,
                        "burn_window_start_utc": BASE_TIME.isoformat(),
                        "burn_window_end_utc": (BASE_TIME + timedelta(minutes=20)).isoformat(),
                        "evaluation_horizon_hours": 4.0,
                        "min_delta_v_m_s": 0.5,
                        "max_delta_v_m_s": 5.0,
                        "target_separation_km": 3.0,
                        "max_candidates": 12,
                        "evaluation_reference_time_utc": BASE_TIME.isoformat(),
                    },
                )
                assert r_opt.status_code == 200
                opt_data = r_opt.json()
                assert opt_data["search_evidence"]["demonstration"]
                assert opt_data["search_evidence"]["burn_times_tested"] == 3
                assert opt_data["status"] == "suitable_candidates_found"
                fin_ref_id = opt_data["finalist_references"][0]["finalist_ref_id"]

                r_get_opt = client.get(f"/api/maneuvers/results/{opt_data['result_id']}")
                assert r_get_opt.status_code == 200

                r_sec = client.post(
                    "/api/maneuvers/secondary-screen",
                    json={
                        "finalist_ref_id": fin_ref_id,
                        "screening_horizon_hours": 4.0,
                        "secondary_threshold_km": 15.0,
                        "min_secondary_separation_km": 3.0,
                        "target_original_separation_km": 3.0,
                    },
                )
                assert r_sec.status_code == 200
                sec_data = r_sec.json()
                assert sec_data["final_status"] == "screened_candidate_meets_modeled_constraints"

                r_assess = client.post(
                    "/api/maneuvers/assess",
                    json={
                        "conjunction_event_id": ev.event_id,
                        "target_norad_id": 25544,
                        "secondary_norad_id": 34454,
                        "burn_window_start_utc": BASE_TIME.isoformat(),
                        "burn_window_end_utc": (BASE_TIME + timedelta(minutes=20)).isoformat(),
                        "evaluation_horizon_hours": 4.0,
                        "min_delta_v_m_s": 0.5,
                        "max_delta_v_m_s": 5.0,
                        "target_separation_km": 3.0,
                        "secondary_threshold_km": 15.0,
                        "min_secondary_separation_km": 3.0,
                        "max_candidates": 12,
                        "evaluation_reference_time_utc": BASE_TIME.isoformat(),
                    },
                )
                assert r_assess.status_code == 200
                assess_data = r_assess.json()
                assert assess_data["secondary_screening"]["observation_end_utc"] == assess_data["search_evidence"]["assessment_end_utc"]
                assert assess_data["final_status"] == "screened_candidate_meets_modeled_constraints"

                r_del = client.delete(f"/api/maneuvers/results/{assess_data['result_id']}")
                assert r_del.status_code == 200
                r_410 = client.get(f"/api/maneuvers/results/{assess_data['result_id']}")
                assert r_410.status_code == 410
                r_404 = client.get("/api/maneuvers/results/never-existed")
                assert r_404.status_code == 404
                r_sec_404 = client.post(
                    "/api/maneuvers/secondary-screen",
                    json={"finalist_ref_id": "forged-id", "screening_horizon_hours": 4.0},
                )
                assert r_sec_404.status_code == 404

        assert maneuver_service.get_resource_stats()["retained_solution_refs"] == 0
        assert collision_service.get_trusted_evidence_stats()["active_leases"] == 0
        assert collision_service.get_catalog_snapshot_stats()["active_snapshot_leases"] == 0


class TestPhase4DClosureRegressions:
    def test_find_all_closest_approaches_preserves_close_minima_in_merged_interval(self):
        from app.services import closest_approach

        t0 = BASE_TIME
        t1 = BASE_TIME + timedelta(seconds=60.0)

        def primary_eval(ts):
            n = len(ts)
            return np.zeros((n, 3), dtype=np.float64), np.zeros((n, 3), dtype=np.float64)

        def secondary_eval(ts):
            n = len(ts)
            pos = np.zeros((n, 3), dtype=np.float64)
            vel = np.zeros((n, 3), dtype=np.float64)
            mask = np.ones(n, dtype=bool)
            for i, dt in enumerate(ts):
                x = (dt - t0).total_seconds()
                if x < 26.0:
                    d = 1.0 + 0.2 * (x - 22.0) ** 2
                elif x < 30.0:
                    d = 1.0 + 0.2 * 16.0 - 0.5 * ((x - 26.0) * (30.0 - x))
                else:
                    d = 1.2 + 0.2 * (x - 30.0) ** 2
                pos[i, 0] = max(0.5, d)
            return pos, vel, mask

        results, unres, inv, _ = closest_approach.find_all_closest_approaches(
            primary_eval=primary_eval,
            secondary_eval_with_mask=secondary_eval,
            window_start_utc=t0,
            window_end_utc=t1,
            threshold_km=10.0,
            initial_scan_points=5,
            heuristic_accel_bound_km_s2=0.05,
        )
        assert unres == 0
        assert inv == 0
        assert len(results) >= 2
        tcas = sorted((r.tca_utc - t0).total_seconds() for r in results)
        assert any(abs(tcas[i + 1] - tcas[i]) < 10.0 for i in range(len(tcas) - 1))

    def test_earlier_and_later_burn_reconstruction_and_target_relaxation_guard(self):
        scr, ev, patched_prop, _ = _setup_synthetic_catalog_encounter(orig_sep_km=1.0)
        req = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME + timedelta(minutes=10),
            burn_window_end_utc=BASE_TIME + timedelta(minutes=30),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            max_candidates=12,
        )
        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            opt_res = optimization_service.optimize_avoidance_maneuver(
                req, ev, scr.summary.completeness, BASE_TIME
            )
            f_rec = opt_res.finalist_reconstructions[0]
            assert f_rec.canonical_observation_start_utc == BASE_TIME + timedelta(minutes=10)
            assert f_rec.bound_target_separation_km == 3.0

            sec_res = secondary_screening_service.screen_finalist_secondary_conjunctions(
                SecondaryScreeningRequest(
                    finalist_ref_id=f_rec.reconstruction_id,
                    screening_horizon_hours=4.0,
                    secondary_threshold_km=2.0,
                    min_secondary_separation_km=3.0,
                    target_original_separation_km=0.5,
                )
            )
        assert sec_res.reconstruction_consistency_passed is True
        assert sec_res.reconstruction_position_error_km is not None
        assert sec_res.reconstruction_position_error_km < 0.05
        assert sec_res.bound_target_original_separation_km == 3.0
        assert sec_res.effective_target_original_separation_km == 3.0
        assert sec_res.effective_detection_threshold_km >= 3.0

    def test_off_grid_finalists_and_rejected_assessment_release(self, monkeypatch):
        from app import config

        scr, ev, prop, _ = _setup_synthetic_catalog_encounter()
        monkeypatch.setattr(config, "SECONDARY_COARSE_STEP_SECONDS", 73)
        # Keep two distinct off-grid epochs on the frontier, independent of
        # the optimizer's sampling order and tie breaking.
        from app.models.maneuver import ManeuverDeltaVInput
        specs = [
            (BASE_TIME + timedelta(seconds=t), ManeuverDeltaVInput(
                radial_m_s=0, along_track_m_s=-dv, cross_track_m_s=0), "-T", dv)
            for t, dv in ((600, 2.75), (601, 4.0))
        ]
        monkeypatch.setattr(optimization_service, "_generate_stratified_candidates",
                            lambda *args, **kwargs: (specs, []))
        req = FinalManeuverAssessmentRequest(
            conjunction_event_id=ev.event_id, dataset_id=ev.dataset_id,
            target_norad_id=25544, secondary_norad_id=34454,
            burn_window_start_utc=BASE_TIME, burn_window_end_utc=BASE_TIME + timedelta(minutes=20),
            evaluation_horizon_hours=4, min_delta_v_m_s=0.5, max_delta_v_m_s=5,
            target_separation_km=3, max_candidates=2,
        )
        sec = secondary_screening_service

        def assess():
            return sec.assess_maneuver_end_to_end(req, ev, scr.summary.completeness, BASE_TIME,
                                                  stop_on_first_acceptable=False)

        def assert_released():
            assert optimization_service.get_reconstruction_stats()["retained_reconstructions"] == 0
            assert collision_service.get_catalog_snapshot_stats()["active_snapshot_leases"] == 0
            assert collision_service.get_trusted_evidence_stats()["active_leases"] == 0
            assert sec.get_secondary_resource_stats()["active_temp_bytes"] == 0
            assert maneuver_service.get_concurrency_stats()["active_integrations"] == 0

        with patch.object(orbit_service, "propagate_batch", side_effect=prop):
            failure = maneuver_service.ManeuverOverloadError("busy")
            register = optimization_service._register_finalist_reconstruction
            registered = []

            def reject_second(rec):
                if registered:
                    raise failure
                register(rec)
                registered.append(rec)

            with patch.object(optimization_service, "_register_finalist_reconstruction", reject_second):
                with pytest.raises(maneuver_service.ManeuverOverloadError):
                    assess()
            assert_released()
            with patch.object(sec, "_acquire_screening_permit", side_effect=failure):
                with pytest.raises(maneuver_service.ManeuverOverloadError):
                    assess()
            assert_released()
            result = assess()
            burns = {f.burn_time_utc for f in result.evaluated_finalist_outcomes}
            assert burns == {spec[0] for spec in specs}
            assert {key[-1] for key in sec._catalog_coarse_cache} == burns
            for outcome in result.evaluated_finalist_outcomes:
                assert outcome.completeness == ScreeningCompleteness.COMPLETE
                assert outcome.coverage.eligible_objects == outcome.coverage.fully_assessed_objects
                assert outcome.dataset_id == ev.dataset_id
            envelope = sec._public_results[result.result_id]
            sec._public_results[result.result_id] = envelope.model_copy(update={"expires_at_utc": BASE_TIME})
            sec._acquire_screening_permit(1024)
            sec._release_screening_permit(1024)
            assert result.result_id not in sec._public_results
            assert_released()

    def test_truncation_ambiguity_and_positive_alternative_selection(self):
        scr, ev, patched_prop, _ = _setup_synthetic_catalog_encounter(orig_sep_km=1.0, worsen_44713=True)
        req = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=20),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            max_candidates=12,
        )
        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            opt_res = optimization_service.optimize_avoidance_maneuver(
                req, ev, scr.summary.completeness, BASE_TIME
            )
        f_rec = opt_res.finalist_reconstructions[0]

        from app import config

        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            with patch.object(config, "SECONDARY_MAX_OUTPUT_ENCOUNTERS", 1):
                trunc_res = secondary_screening_service.screen_finalist_secondary_conjunctions(
                    SecondaryScreeningRequest(
                        finalist_ref_id=f_rec.reconstruction_id,
                        screening_horizon_hours=4.0,
                        secondary_threshold_km=25.0,
                        min_secondary_separation_km=3.0,
                        diagnostic_mode=True,
                    )
                )
        assert trunc_res.total_secondary_encounters_detected >= 1
        if trunc_res.total_secondary_encounters_detected > 1:
            assert trunc_res.truncated_secondary_encounters == trunc_res.total_secondary_encounters_detected - 1
            assert len(trunc_res.secondary_encounters) == 1

        # The truncation fixture puts 44713 only 3 km away and can conflict
        # with the second burn too. Isolate the scripted first-only conflict.
        secondary_screening_service.clear_secondary_screening_cache()

        def isolated_alt_prop(records, timestamps):
            batch = patched_prop(records, timestamps)
            for i, rec in enumerate(records):
                if rec.norad_cat_id == 44713:
                    batch.positions_km[i] = [70000.0, 0.0, 0.0]
                    batch.velocities_km_s[i] = 0.0
            return batch

        orig_screen = secondary_screening_service.screen_finalist_secondary_conjunctions
        call_counter = {"n": 0}

        def alt_screen(sec_req, **kwargs):
            res = orig_screen(sec_req, **kwargs)
            call_counter["n"] += 1
            if call_counter["n"] == 1:
                return res.model_copy(
                    update={
                        "final_status": FinalAssessmentStatus.SCREENED_CANDIDATE_SECONDARY_CONFLICT,
                        "conflict_count": 1,
                    }
                )
            return res

        assess_req = FinalManeuverAssessmentRequest(
            conjunction_event_id=ev.event_id,
            target_norad_id=25544,
            secondary_norad_id=34454,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=20),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            secondary_threshold_km=15.0,
            min_secondary_separation_km=3.0,
            max_candidates=12,
            max_finalists_to_screen=3,
        )
        with patch.object(orbit_service, "propagate_batch", side_effect=isolated_alt_prop):
            with patch.object(
                secondary_screening_service,
                "screen_finalist_secondary_conjunctions",
                side_effect=alt_screen,
            ):
                assess_res = secondary_screening_service.assess_maneuver_end_to_end(
                    assess_req, ev, scr.summary.completeness, BASE_TIME, stop_on_first_acceptable=True
                )
        assert assess_res.final_status == FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS
        assert len(assess_res.evaluated_finalist_outcomes) >= 2
        assert assess_res.selected_candidate is not None
        assert assess_res.selected_candidate.candidate_id == assess_res.evaluated_finalist_outcomes[1].candidate_id

        expected_fin_pool = sorted(
            [
                f
                for f in opt_res.finalist_reconstructions
                if f.candidate_status == CandidateStatus.SUITABLE_TARGET_MET
            ],
            key=lambda f: (f.delta_v.magnitude_m_s, f.burn_time_utc, f.candidate_id),
        )[:3]
        assert len(expected_fin_pool) >= 2
        t_check = BASE_TIME + timedelta(hours=3)
        f_first = expected_fin_pool[0]
        f_alt = expected_fin_pool[1]
        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            r_first = optimization_service.reconstruct_finalist_trajectory(f_first, [t_check])
            r_alt = optimization_service.reconstruct_finalist_trajectory(f_alt, [t_check])
        p_first = np.array([
            r_first.sample_positions_gcrs_km[0].x_km,
            r_first.sample_positions_gcrs_km[0].y_km,
            r_first.sample_positions_gcrs_km[0].z_km,
        ])
        v_first = np.array([
            r_first.sample_velocities_gcrs_km_s[0].vx_km_s,
            r_first.sample_velocities_gcrs_km_s[0].vy_km_s,
            r_first.sample_velocities_gcrs_km_s[0].vz_km_s,
        ])
        p_alt = np.array([
            r_alt.sample_positions_gcrs_km[0].x_km,
            r_alt.sample_positions_gcrs_km[0].y_km,
            r_alt.sample_positions_gcrs_km[0].z_km,
        ])
        diff_vec = p_first - p_alt
        diff_norm = float(np.linalg.norm(diff_vec))
        assert diff_norm > 1e-6
        u_dir = diff_vec / diff_norm
        p_conflict = p_first + 0.5 * u_dir
        min_sec_sep = min(2.0, 0.5 + 0.5 * diff_norm)
        ortho = np.cross(v_first, u_dir)
        ortho_norm = float(np.linalg.norm(ortho))
        if ortho_norm < 1e-6:
            ortho = np.cross(np.array([0.0, 0.0, 1.0]), u_dir)
            ortho_norm = float(np.linalg.norm(ortho))
        v_sec_perp = 7.5 * (ortho / ortho_norm)

        def real_conflict_prop(records, timestamps):
            res_b = patched_prop(records, timestamps)
            for ri, rec in enumerate(records):
                if rec.norad_cat_id == 44713:
                    for ti, dt in enumerate(timestamps):
                        dt_s = (dt - t_check).total_seconds()
                        res_b.positions_km[ri, ti] = p_conflict + dt_s * v_sec_perp
                        res_b.velocities_km_s[ri, ti] = v_sec_perp
                    res_b.validity_mask[ri, :] = True
            return res_b

        sample_grid = [
            f_first.canonical_observation_start_utc + timedelta(seconds=60 * k)
            for k in range(int((f_first.canonical_observation_end_utc - f_first.canonical_observation_start_utc).total_seconds() // 60) + 1)
        ]
        if f_first.canonical_observation_end_utc not in sample_grid:
            sample_grid.append(f_first.canonical_observation_end_utc)
        with patch.object(orbit_service, "propagate_batch", side_effect=real_conflict_prop):
            r_first_full = optimization_service.reconstruct_finalist_trajectory(f_first, sample_grid)
            r_alt_full = optimization_service.reconstruct_finalist_trajectory(f_alt, sample_grid)
        sec_pos_grid = np.array([
            p_conflict + (dt - t_check).total_seconds() * v_sec_perp for dt in sample_grid
        ])
        first_pos_grid = np.array([
            [p.x_km, p.y_km, p.z_km] for p in r_first_full.sample_positions_gcrs_km
        ])
        alt_pos_grid = np.array([
            [p.x_km, p.y_km, p.z_km] for p in r_alt_full.sample_positions_gcrs_km
        ])
        first_min_sep = float(np.min(np.linalg.norm(first_pos_grid - sec_pos_grid, axis=1)))
        alt_min_sep = float(np.min(np.linalg.norm(alt_pos_grid - sec_pos_grid, axis=1)))
        assert first_min_sep < min_sec_sep
        assert alt_min_sep >= min_sec_sep + 0.25

        secondary_screening_service.clear_secondary_screening_cache()
        maneuver_service.clear_maneuver_cache()

        real_assess_req = FinalManeuverAssessmentRequest(
            conjunction_event_id=ev.event_id,
            target_norad_id=25544,
            secondary_norad_id=34454,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=20),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            secondary_threshold_km=15.0,
            min_secondary_separation_km=min_sec_sep,
            max_candidates=12,
            max_finalists_to_screen=3,
        )
        def _independent_min_sep(rec, sec_p0, sec_vel, t_ref):
            t_a = rec.canonical_observation_start_utc
            t_b = rec.canonical_observation_end_utc
            total_s = (t_b - t_a).total_seconds()
            dense_ts = [t_a + timedelta(seconds=float(k)) for k in range(0, int(total_s) + 1, 10)]
            if dense_ts[-1] != t_b:
                dense_ts.append(t_b)
            with patch.object(orbit_service, "propagate_batch", side_effect=real_conflict_prop):
                r_dense = optimization_service.reconstruct_finalist_trajectory(rec, dense_ts)
            p_arr = np.array([[p.x_km, p.y_km, p.z_km] for p in r_dense.sample_positions_gcrs_km])
            s_arr = np.array([sec_p0 + (dt - t_ref).total_seconds() * sec_vel for dt in dense_ts])
            d_arr = np.linalg.norm(p_arr - s_arr, axis=1)
            idx_min = int(np.argmin(d_arr))
            lo_s = max(0.0, (dense_ts[max(0, idx_min - 1)] - t_a).total_seconds())
            hi_s = min(total_s, (dense_ts[min(len(dense_ts) - 1, idx_min + 1)] - t_a).total_seconds())
            phi = (5.0 ** 0.5 - 1.0) / 2.0

            def _eval_sep(off_s):
                dt_q = t_a + timedelta(seconds=float(off_s))
                with patch.object(orbit_service, "propagate_batch", side_effect=real_conflict_prop):
                    rq = optimization_service.reconstruct_finalist_trajectory(rec, [dt_q])
                pq = np.array([
                    rq.sample_positions_gcrs_km[0].x_km,
                    rq.sample_positions_gcrs_km[0].y_km,
                    rq.sample_positions_gcrs_km[0].z_km,
                ])
                sq = sec_p0 + (dt_q - t_ref).total_seconds() * sec_vel
                return float(np.linalg.norm(pq - sq))

            a_s, b_s = lo_s, hi_s
            c_s = b_s - phi * (b_s - a_s)
            d_s = a_s + phi * (b_s - a_s)
            fc, fd = _eval_sep(c_s), _eval_sep(d_s)
            for _ in range(25):
                if fc < fd:
                    b_s, d_s, fd = d_s, c_s, fc
                    c_s = b_s - phi * (b_s - a_s)
                    fc = _eval_sep(c_s)
                else:
                    a_s, c_s, fc = c_s, d_s, fd
                    d_s = a_s + phi * (b_s - a_s)
                    fd = _eval_sep(d_s)
            best_s = 0.5 * (a_s + b_s)
            return _eval_sep(best_s), t_a + timedelta(seconds=best_s)

        ind_first_sep, _ = _independent_min_sep(f_first, p_conflict, v_sec_perp, t_check)
        ind_alt_sep, _ = _independent_min_sep(f_alt, p_conflict, v_sec_perp, t_check)
        assert ind_first_sep < min_sec_sep
        assert ind_alt_sep >= min_sec_sep + 1.0

        with patch.object(orbit_service, "propagate_batch", side_effect=real_conflict_prop):
            real_assess_res = secondary_screening_service.assess_maneuver_end_to_end(
                real_assess_req,
                ev,
                scr.summary.completeness,
                BASE_TIME,
                stop_on_first_acceptable=True,
            )
        assert real_assess_res.final_status == FinalAssessmentStatus.SCREENED_CANDIDATE_MEETS_MODELED_CONSTRAINTS
        assert len(real_assess_res.evaluated_finalist_outcomes) >= 2
        assert real_assess_res.evaluated_finalist_outcomes[0].candidate_id == f_first.candidate_id
        assert real_assess_res.evaluated_finalist_outcomes[0].final_status == FinalAssessmentStatus.SCREENED_CANDIDATE_SECONDARY_CONFLICT
        assert real_assess_res.evaluated_finalist_outcomes[0].conflict_count >= 1
        assert any(
            e.secondary_norad_id == 44713 and e.violates_secondary_constraint
            for e in real_assess_res.evaluated_finalist_outcomes[0].secondary_encounters
        )
        assert real_assess_res.selected_candidate is not None
        assert real_assess_res.selected_candidate.candidate_id == f_alt.candidate_id
        assert real_assess_res.selected_candidate.candidate_id != f_first.candidate_id
        assert (real_assess_res.selected_candidate.post_maneuver_closest_approach.minimum_separation_km or 0.0) >= 3.0

        with patch("app.services.satellite_service._fetch_csv", side_effect=_mock_fetch_all):
            recs_all = satellite_service.get_all_satellites()[0]
        target_rec = [r for r in recs_all if r.norad_cat_id == 25544][0]
        other_rec = [r for r in recs_all if r.norad_cat_id != 25544 and r.norad_cat_id != 34454][0]
        ca1 = ClosestApproachResult(
            status=ClosestApproachStatus.CONVERGED,
            refinement_iterations=10,
            function_evaluations=50,
            minimum_separation_km=8.0,
            tca_utc=BASE_TIME + timedelta(seconds=1000),
            relative_speed_km_s=10.0,
        )
        ca2 = ClosestApproachResult(
            status=ClosestApproachStatus.CONVERGED,
            refinement_iterations=10,
            function_evaluations=50,
            minimum_separation_km=8.5,
            tca_utc=BASE_TIME + timedelta(seconds=1050),
            relative_speed_km_s=10.0,
        )
        ambig_1_to_2 = secondary_screening_service._associate_encounters(
            [ca1],
            [ca1, ca2],
            other_rec,
            target_rec,
            "ds-1",
            BASE_TIME,
            False,
            15.0,
            3.0,
            RiskLevel.LOW,
            True,
        )
        assert any(c.association_status == EncounterAssociationStatus.AMBIGUOUS_ASSOCIATION for c in ambig_1_to_2)
        ambig_2_to_1 = secondary_screening_service._associate_encounters(
            [ca1, ca2],
            [ca1],
            other_rec,
            target_rec,
            "ds-1",
            BASE_TIME,
            False,
            15.0,
            3.0,
            RiskLevel.LOW,
            True,
        )
        assert any(c.association_status == EncounterAssociationStatus.AMBIGUOUS_ASSOCIATION for c in ambig_2_to_1)

    def test_atomic_rollback_pinning_expiration_and_unknown_delete(self):
        scr, ev, patched_prop, _ = _setup_synthetic_catalog_encounter(orig_sep_km=1.0)
        req = OptimizationRequest(
            target_norad_id=25544,
            secondary_norad_id=34454,
            conjunction_event_id=ev.event_id,
            burn_window_start_utc=BASE_TIME,
            burn_window_end_utc=BASE_TIME + timedelta(minutes=20),
            evaluation_horizon_hours=4.0,
            min_delta_v_m_s=0.5,
            max_delta_v_m_s=5.0,
            target_separation_km=3.0,
            max_candidates=12,
        )
        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            with patch.object(
                collision_service,
                "acquire_catalog_snapshot_lease",
                side_effect=RuntimeError("lease failed"),
            ):
                with pytest.raises(InvalidParametersError, match="lease failed"):
                    optimization_service.optimize_avoidance_maneuver(
                        req, ev, scr.summary.completeness, BASE_TIME
                    )
        assert maneuver_service.get_resource_stats()["retained_solution_refs"] == 0
        assert collision_service.get_trusted_evidence_stats()["active_leases"] == 0

        with patch.object(orbit_service, "propagate_batch", side_effect=patched_prop):
            opt_res = optimization_service.optimize_avoidance_maneuver(
                req, ev, scr.summary.completeness, BASE_TIME
            )
        f_rec = opt_res.finalist_reconstructions[0]
        pinned = optimization_service.get_finalist_reconstruction(f_rec.reconstruction_id, pin=True)
        optimization_service.release_finalist_reconstruction(f_rec)
        assert collision_service.get_trusted_evidence_stats()["active_leases"] > 0
        assert collision_service.get_catalog_snapshot_stats()["active_snapshot_leases"] > 0
        optimization_service.unpin_finalist_reconstruction(pinned.reconstruction_id)
        with pytest.raises(InvalidParametersError, match="expired"):
            optimization_service.get_finalist_reconstruction(f_rec.reconstruction_id)

        with TestClient(app) as client:
            r_del_404 = client.delete("/api/maneuvers/results/does-not-exist")
            assert r_del_404.status_code == 200
            assert r_del_404.json()["released"] is False
            r_get_404 = client.get("/api/maneuvers/results/does-not-exist")
            assert r_get_404.status_code == 404


def test_public_window_clipping_validation_and_exclusion():
    from app.routers import maneuver_router

    _, ev, prop, _ = _setup_synthetic_catalog_encounter()
    payload = {
        "conjunction_event_id": ev.event_id, "target_norad_id": 25544, "secondary_norad_id": 34454,
        "burn_window_start_utc": (ev.tca_utc - timedelta(hours=9)).astimezone(
            timezone(timedelta(hours=5, minutes=30))).isoformat(),
        "burn_window_end_utc": (ev.tca_utc - timedelta(minutes=30)).isoformat(),
        "evaluation_reference_time_utc": BASE_TIME.isoformat(), "evaluation_horizon_hours": 1,
        "max_candidates": 2, "target_separation_km": 50, "lead_time_seconds": 60,
    }
    url = "/api/maneuvers/optimize"
    with TestClient(app) as client, patch.object(orbit_service, "propagate_batch", side_effect=prop):
        with patch.object(orbit_service, "KESSLER_DEMO_REFERENCE_TIME", None):
            assert client.post(url, json=payload).status_code == 410
        with patch.object(orbit_service, "KESSLER_DEMO_REFERENCE_TIME", BASE_TIME):
            with maneuver_router._manual_search:
                assert client.post(url, json=payload).status_code == 429
                assert client.post("/api/maneuvers/assess", json=payload).status_code == 429
            for invalid in ({"min_delta_v_m_s": 12}, {"permitted_directions": ["+T", "unknown"]},
                            {"lead_time_seconds": 2000}, {"evaluation_horizon_hours": 72}):
                assert client.post(url, json={**payload, **invalid}).status_code == 422
            response = client.post(url, json=payload)
            assert response.status_code == 200, response.text
            result = response.json()
            evidence = result["search_evidence"]
            assert datetime.fromisoformat(evidence["effective_start_utc"]) == BASE_TIME + timedelta(minutes=1)
            assert datetime.fromisoformat(evidence["assessment_end_utc"]) == ev.tca_utc + timedelta(hours=2)
            assert any("Insufficient" in w for w in result["warnings"])
            assert sum(evidence["outcomes"].values()) == result["candidates_evaluated"]
            for field, value, code in (("data_source_status", "unavailable", 503), ("freshness", "stale", 200)):
                obj = ev.object_a.model_copy(update={field: type(getattr(ev.object_a, field))(value)})
                event = ev.model_copy(update={"object_a": obj})
                with patch.object(collision_service, "resolve_trusted_conjunction_by_id", return_value=(event, None)):
                    if code == 503:
                        assert client.post(url, json=payload).status_code == code
                    else:
                        evidence = secondary_screening_service._search_evidence(
                            optimization_service.OptimizationRequest(**payload),
                            optimization_service.OptimizationResult(
                                optimization_id="fixture", status="no_suitable_candidate",
                                nominal_reference=result["nominal_reference"]),
                            event, "central_plus_j2")
                        assert evidence.freshness[0] == "stale"


@pytest.mark.parametrize("minutes", [75, 90, 120, 360, 540])
def test_bounded_preset_coverage(minutes):
    start = BASE_TIME - timedelta(minutes=minutes)
    end = BASE_TIME - timedelta(minutes=30)
    specs, _ = optimization_service._generate_stratified_candidates(
        start, end, 0.05, 2.0, optimization_service.OptimizationSearchProfile.DEFAULT, 12, None)
    times = {s[0] for s in specs}
    assert {start, end} <= times and min(times) == start and max(times) == end
    assert len(times) == (9 if minutes >= 360 else 3)
    assert len(specs) == 12


@pytest.mark.parametrize("hours", [6, 9])
def test_long_window_through_tca(hours):
    _, event, prop, _ = _setup_synthetic_catalog_encounter()
    start = event.tca_utc - timedelta(hours=hours)
    request = optimization_service.OptimizationRequest(
        target_norad_id=25544, secondary_norad_id=34454, conjunction_event_id=event.event_id,
        burn_window_start_utc=start, burn_window_end_utc=event.tca_utc - timedelta(minutes=30),
        evaluation_horizon_hours=4, target_separation_km=500, max_candidates=3,
    )
    with patch.object(orbit_service, "propagate_batch", side_effect=prop):
        result = optimization_service.optimize_avoidance_maneuver(request, event, evaluation_reference_time_utc=start)
    assert result.nominal_reference.evaluation_window_start_utc == start
    assert result.nominal_reference.evaluation_window_end_utc > event.tca_utc
    assert result.candidates_evaluated == 3
    assert {c.burn_time_utc for c in result.all_candidates} >= {start, request.burn_window_end_utc}
