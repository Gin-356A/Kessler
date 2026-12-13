"""
Deterministic tests for the Collision Simulation Laboratory (Step 7).
"""

import asyncio
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi import HTTPException

from app import config
from app.models.collision import ScreeningMode
from app.models.satellite import SatelliteRecord
from app.models.simulation import (
    SecondaryScreeningStatus,
    SimulationArchivedDemoRequest,
    SimulationAvoidanceRequest,
    SimulationFrame,
    SimulationFromConjunctionRequest,
    SimulationMode,
    SimulationObjectRole,
)
from app.routers import simulation_router
from app.services import collision_service, satellite_service, simulation_service


@pytest.fixture(autouse=True)
def _clean_sim_state():
    simulation_service.clear_scenarios_for_testing()
    yield
    simulation_service.clear_scenarios_for_testing()


def test_archived_demo_mode_a_and_non_divisible_steps():
    req = SimulationArchivedDemoRequest(
        mode=SimulationMode.PREDICTED_CLOSE_APPROACH,
        window_before_seconds=10.0,
        window_after_seconds=10.0,
        step_seconds=3.0,
    )
    meta = simulation_service.create_archived_demo_scenario(req, session_id="sess-a")

    assert meta.mode == SimulationMode.PREDICTED_CLOSE_APPROACH
    assert meta.primary_object.norad_cat_id == 47385
    assert meta.secondary_object.norad_cat_id == 48454
    assert "Archived prediction" in meta.source.source_label
    assert meta.hypothetical_assumption is None
    assert meta.source.original_miss_distance_km == pytest.approx(0.4246158, rel=1e-4)
    assert meta.source.original_relative_velocity_km_s == pytest.approx(11.608257, rel=1e-4)
    assert meta.source.original_risk_score == pytest.approx(76.7865, rel=1e-3)
    assert config.RISK_THRESHOLD_CRITICAL == 75.0
    assert meta.source.original_risk_classification == "CRITICAL"
    assert meta.source.scientific_confidence == "MEDIUM"

    # Verify ENCOUNTER_LOCAL orthonormal right-handed basis
    b = meta.encounter_local_frame
    x = np.array(b.x_axis_gcrs)
    y = np.array(b.y_axis_gcrs)
    z = np.array(b.z_axis_gcrs)
    assert np.linalg.norm(x) == pytest.approx(1.0, abs=1e-9)
    assert np.linalg.norm(y) == pytest.approx(1.0, abs=1e-9)
    assert np.linalg.norm(z) == pytest.approx(1.0, abs=1e-9)
    assert np.dot(x, y) == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(np.cross(x, y), z, atol=1e-9)

    traj = simulation_service.get_scenario_trajectory(
        meta.scenario_id,
        frame=SimulationFrame.ENCOUNTER_LOCAL,
        session_id="sess-a",
    )
    t_rels = [s.t_rel_tca_seconds for s in traj.samples]
    assert t_rels[0] == pytest.approx(-10.0)
    assert t_rels[-1] == pytest.approx(10.0)
    assert 0.0 in t_rels
    tca_samples = [s for s in traj.samples if s.is_tca]
    assert len(tca_samples) == 1
    assert tca_samples[0].separation_km == pytest.approx(0.4246158, rel=1e-4)
    assert tca_samples[0].primary_itrf_km is not None
    assert tca_samples[0].primary_orientation_quat is not None


def test_archived_demo_mode_b_counterfactual_isolation():
    req_a = SimulationArchivedDemoRequest(
        mode=SimulationMode.PREDICTED_CLOSE_APPROACH,
        window_before_seconds=30.0,
        window_after_seconds=30.0,
        step_seconds=5.0,
    )
    req_b = SimulationArchivedDemoRequest(
        mode=SimulationMode.HYPOTHETICAL_COLLISION,
        window_before_seconds=30.0,
        window_after_seconds=30.0,
        step_seconds=5.0,
    )
    meta_a = simulation_service.create_archived_demo_scenario(req_a, session_id="sess-b")
    meta_b = simulation_service.create_archived_demo_scenario(req_b, session_id="sess-b")

    assert meta_b.hypothetical_assumption is not None
    assert meta_b.hypothetical_assumption.modified_norad_cat_id == 48454
    assert meta_b.hypothetical_assumption.hypothetical_miss_distance_km == 0.0
    assert meta_b.hypothetical_assumption.original_miss_distance_km == pytest.approx(
        meta_a.source.original_miss_distance_km, rel=1e-9
    )
    assert meta_b.step9_impact.impact_time_utc == meta_b.source.original_tca_utc

    traj_a = simulation_service.get_scenario_trajectory(meta_a.scenario_id, session_id="sess-b")
    traj_b = simulation_service.get_scenario_trajectory(meta_b.scenario_id, session_id="sess-b")

    tca_a = next(s for s in traj_a.samples if s.is_tca)
    tca_b = next(s for s in traj_b.samples if s.is_tca)
    assert tca_b.separation_km == pytest.approx(0.0, abs=1e-9)
    assert tca_a.separation_km == pytest.approx(0.4246158, rel=1e-4)

    # Endpoints match genuine SGP4 trajectories (taper w = 0 at boundaries)
    assert np.allclose(traj_a.samples[0].secondary_gcrs_km, traj_b.samples[0].secondary_gcrs_km, atol=1e-9)
    assert np.allclose(traj_a.samples[-1].secondary_gcrs_km, traj_b.samples[-1].secondary_gcrs_km, atol=1e-9)


def test_degenerate_local_basis_fallback():
    r_pri = np.array([7000.0, 0.0, 0.0])
    v_pri = np.array([0.0, 7.5, 0.0])
    v_sec = np.array([0.0, 7.5, 0.0])  # zero relative velocity -> fallback
    basis, rot = simulation_service._build_encounter_local_basis(r_pri, v_pri, v_sec)
    assert basis.degenerate_fallback_used is True
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-9)


def test_trusted_conjunction_import_and_lifecycle(monkeypatch):
    payload = json.loads(open(config.SIMULATION_ARCHIVED_DEMO_PATH, "r", encoding="utf-8").read())
    records = [SatelliteRecord.model_validate(item) for item in payload["records"]]
    ref_time = datetime.fromisoformat(payload["reference_time_utc"].replace("Z", "+00:00"))

    from app.models.satellite import DataSourceStatus

    monkeypatch.setattr(satellite_service, "get_dataset_cache_token", lambda: "test-sim-token")
    groups = {r.category: [] for r in records}
    for record in records:
        groups[record.category].append(record)
    monkeypatch.setattr(
        satellite_service, "capture_dataset_snapshot_with_token",
        lambda: (groups, {}, {c: DataSourceStatus.PERSISTED for c in groups}, True, "test-sim-token"),
    )

    screen_resp = collision_service.screen_collisions(
        mode=ScreeningMode.ALL_PAIRS,
        threshold_km=15.0,
        horizon_hours=12.0,
        step_seconds=120,
        start_time=ref_time,
    )
    assert len(screen_resp.events) > 0
    ev = screen_resp.events[0]

    meta = simulation_service.create_scenario_from_conjunction(
        SimulationFromConjunctionRequest(
            event_id=ev.event_id,
            dataset_id=ev.dataset_id,
            mode=SimulationMode.PREDICTED_CLOSE_APPROACH,
            window_before_seconds=30.0,
            window_after_seconds=30.0,
            step_seconds=5.0,
        ),
        session_id="sess-live",
    )
    assert meta.primary_object.norad_cat_id == ev.object_a.norad_cat_id

    # Session isolation (403)
    with pytest.raises(simulation_service.SimulationAccessDeniedError) as exc_403:
        simulation_service.get_scenario_metadata(meta.scenario_id, session_id="other-sess")
    assert simulation_router._handle_simulation_error(exc_403.value).status_code == 403

    # Delete & 404
    del_resp = simulation_service.delete_scenario(meta.scenario_id, session_id="sess-live")
    assert del_resp.deleted is True

    with pytest.raises(simulation_service.SimulationNotFoundError) as exc_404:
        simulation_service.get_scenario_metadata(meta.scenario_id, session_id="sess-live")
    assert simulation_router._handle_simulation_error(exc_404.value).status_code == 404


def test_validation_and_expiration_errors():
    with pytest.raises(simulation_service.SimulationValidationError) as exc_422:
        simulation_service.create_archived_demo_scenario(
            SimulationArchivedDemoRequest(
                mode=SimulationMode.PREDICTED_CLOSE_APPROACH,
                window_before_seconds=99999.0,
                window_after_seconds=10.0,
                step_seconds=1.0,
            ),
            session_id="sess-err",
        )
    assert simulation_router._handle_simulation_error(exc_422.value).status_code == 422

    meta = simulation_service.create_archived_demo_scenario(
        SimulationArchivedDemoRequest(
            mode=SimulationMode.PREDICTED_CLOSE_APPROACH,
            window_before_seconds=10.0,
            window_after_seconds=10.0,
            step_seconds=5.0,
        ),
        session_id="sess-exp",
    )
    with simulation_service._scenario_lock:
        simulation_service._scenarios[meta.scenario_id].expires_monotonic -= 10000.0

    with pytest.raises(simulation_service.SimulationExpiredError) as exc_410:
        simulation_service.get_scenario_metadata(meta.scenario_id, session_id="sess-exp")
    assert simulation_router._handle_simulation_error(exc_410.value).status_code == 410


def test_step10_avoidance_maneuver_and_guards():
    meta_a = simulation_service.create_archived_demo_scenario(
        SimulationArchivedDemoRequest(
            mode=SimulationMode.PREDICTED_CLOSE_APPROACH,
            window_before_seconds=30.0,
            window_after_seconds=30.0,
            step_seconds=5.0,
        ),
        session_id="sess-avoid",
    )

    avoid_res = simulation_service.compute_avoidance_for_scenario(
        meta_a.scenario_id,
        SimulationAvoidanceRequest(
            target_role=SimulationObjectRole.PRIMARY,
            lead_time_seconds=1800.0,
            along_track_m_s=1.5,
            radial_m_s=0.0,
            cross_track_m_s=0.0,
        ),
        session_id="sess-avoid",
    )
    assert avoid_res.target_norad_cat_id == meta_a.primary_object.norad_cat_id
    assert avoid_res.adjusted_miss_distance_km > avoid_res.original_miss_distance_km
    assert avoid_res.delta_v_magnitude_m_s == pytest.approx(1.5, rel=1e-4)
    assert avoid_res.secondary_screening_status == SecondaryScreeningStatus.NOT_PERFORMED
    assert len(avoid_res.samples) == meta_a.sample_count
    assert avoid_res.adjusted_tca_utc != avoid_res.original_tca_utc

    # Worsening maneuver is reported accurately with negative miss_distance_change_km
    worse_res = simulation_service.compute_avoidance_for_scenario(
        meta_a.scenario_id,
        SimulationAvoidanceRequest(
            target_role=SimulationObjectRole.PRIMARY,
            lead_time_seconds=1800.0,
            along_track_m_s=-0.2,
            radial_m_s=0.0,
            cross_track_m_s=0.0,
        ),
        session_id="sess-avoid",
    )
    assert worse_res.adjusted_miss_distance_km < worse_res.original_miss_distance_km
    assert worse_res.miss_distance_change_km < 0.0

    # Out-of-range maneuver input rejected by schema validation
    with pytest.raises(Exception):
        SimulationAvoidanceRequest(
            target_role=SimulationObjectRole.PRIMARY,
            lead_time_seconds=1800.0,
            along_track_m_s=999.0,
        )

    # Clear avoidance restores clean state
    cleared = simulation_service.clear_avoidance_for_scenario(meta_a.scenario_id, session_id="sess-avoid")
    assert cleared.deleted is True

    # Mode B counterfactual scenario cannot be used for avoidance
    meta_b = simulation_service.create_archived_demo_scenario(
        SimulationArchivedDemoRequest(
            mode=SimulationMode.HYPOTHETICAL_COLLISION,
            window_before_seconds=15.0,
            window_after_seconds=15.0,
            step_seconds=5.0,
        ),
        session_id="sess-avoid",
    )
    with pytest.raises(simulation_service.SimulationValidationError) as exc_mode_b:
        simulation_service.compute_avoidance_for_scenario(
            meta_b.scenario_id,
            SimulationAvoidanceRequest(
                target_role=SimulationObjectRole.PRIMARY,
                lead_time_seconds=1800.0,
                along_track_m_s=1.0,
            ),
            session_id="sess-avoid",
        )
    assert simulation_router._handle_simulation_error(exc_mode_b.value).status_code == 422


def test_serialized_contracts_match_frontend_types():
    caps = asyncio.run(simulation_router.get_simulation_capabilities()) if False else simulation_service.get_capabilities()
    caps_json = caps.model_dump(mode="json")
    assert set(caps_json.keys()) >= {
        "max_half_window_seconds",
        "min_step_seconds",
        "max_step_seconds",
        "archived_demo_available",
        "supported_modes",
        "supported_frames",
    }

    meta = simulation_service.create_archived_demo_scenario(
        SimulationArchivedDemoRequest(
            mode=SimulationMode.PREDICTED_CLOSE_APPROACH,
            window_before_seconds=10.0,
            window_after_seconds=10.0,
            step_seconds=5.0,
        ),
        session_id="sess-json",
    )
    meta_json = meta.model_dump(mode="json")
    assert meta_json["source"]["scientific_confidence"] in {"HIGH", "MEDIUM", "LOW"}
    assert meta_json["source"]["original_risk_classification"] in {"CRITICAL", "HIGH", "MODERATE", "LOW"}

    traj_json = simulation_service.get_scenario_trajectory(
        meta.scenario_id,
        frame=SimulationFrame.ENCOUNTER_LOCAL,
        session_id="sess-json",
    ).model_dump(mode="json")
    assert traj_json["samples"][0]["primary_itrf_km"] is not None
    assert traj_json["samples"][0]["primary_local_km"] is not None


@pytest.mark.skipif(
    sys.platform == "win32" and os.getenv("KESSLER_RUN_ASGI_TESTS") != "1",
    reason="Windows sandbox blocks asyncio socketpair; run locally with KESSLER_RUN_ASGI_TESTS=1",
)
def test_asgi_http_simulation_lifecycle():
    import httpx
    from app.main import app

    async def _run():
        transport = httpx.ASGITransport(app=app)
        headers = {"X-Kessler-Session-Id": "asgi-sess-1"}
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_caps = await client.get("/api/simulations/capabilities")
            assert r_caps.status_code == 200

            r_demo = await client.post(
                "/api/simulations/archived-demo",
                json={
                    "mode": "predicted_close_approach",
                    "window_before_seconds": 15.0,
                    "window_after_seconds": 15.0,
                    "step_seconds": 5.0,
                },
                headers=headers,
            )
            assert r_demo.status_code == 200
            sid = r_demo.json()["scenario_id"]

            r_traj = await client.get(
                f"/api/simulations/{sid}/trajectory?frame=encounter_local",
                headers=headers,
            )
            assert r_traj.status_code == 200

            r_avoid = await client.post(
                f"/api/simulations/{sid}/avoidance",
                json={
                    "target_role": "primary",
                    "lead_time_seconds": 1800.0,
                    "along_track_m_s": 1.0,
                    "radial_m_s": 0.0,
                    "cross_track_m_s": 0.0,
                },
                headers=headers,
            )
            assert r_avoid.status_code == 200

            r_del = await client.delete(f"/api/simulations/{sid}", headers=headers)
            assert r_del.status_code == 200

    asyncio.run(_run())
