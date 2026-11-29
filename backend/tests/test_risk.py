import json
import math
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from app import config
from app.models.collision import (
    ConjunctionEvent,
    ConjunctionObjectState,
    ScreeningCompleteness,
    ScreeningMode,
    ScreeningSummary,
)
from app.models.orbit import CartesianPosition, CartesianVelocity
from app.models.risk import DataConfidenceLevel, RiskLevel
from app.models.satellite import DataFreshness, SatelliteCategory
from app.services import risk_service
from app.services.orbit_service import InvalidParametersError

BASE_REF = datetime(2026, 11, 28, 6, 30, 0, tzinfo=timezone.utc)


def _make_obj(
    norad_id: int,
    name: str,
    category: SatelliteCategory,
    freshness: DataFreshness = DataFreshness.FRESH,
    source_status: str = "live",
    age_sec: float | None = 3600.0,
    epoch_utc: str | None = "2026-11-28T05:30:00Z",
) -> ConjunctionObjectState:
    return ConjunctionObjectState(
        object_name=name,
        norad_cat_id=norad_id,
        category=category,
        orbital_epoch_utc=epoch_utc,
        retrieved_at_utc=BASE_REF,
        position_gcrs_km=CartesianPosition(x_km=7000.0, y_km=0.0, z_km=0.0),
        velocity_gcrs_km_s=CartesianVelocity(vx_km_s=0.0, vy_km_s=7.5, vz_km_s=0.0, speed_km_s=7.5),
        orbital_element_age_at_tca_seconds=age_sec,
        freshness=freshness,
        data_source_status=source_status,
    )


def _make_event(
    event_id: str = "ev-1",
    dataset_id: str = "ds-test",
    sep_km: float = 1.0,
    rel_speed_km_s: float = 10.0,
    time_until_sec: float = 3600.0,
    has_passed: bool = False,
    refinement_status: str = "converged",
    tol_sec: float | None = 0.004,
    boundary: bool = False,
    obj_a: ConjunctionObjectState | None = None,
    obj_b: ConjunctionObjectState | None = None,
) -> ConjunctionEvent:
    tca = BASE_REF + timedelta(seconds=time_until_sec)
    return ConjunctionEvent(
        event_id=event_id,
        dataset_id=dataset_id,
        tca_utc=tca,
        minimum_separation_km=sep_km,
        relative_speed_km_s=rel_speed_km_s,
        relative_position_gcrs_km=CartesianPosition(x_km=sep_km, y_km=0.0, z_km=0.0),
        relative_velocity_gcrs_km_s=CartesianVelocity(
            vx_km_s=rel_speed_km_s, vy_km_s=0.0, vz_km_s=0.0, speed_km_s=rel_speed_km_s
        ),
        time_until_tca_seconds=time_until_sec,
        has_passed=has_passed,
        refinement_status=refinement_status,
        achieved_tolerance_seconds=tol_sec,
        is_boundary_constrained=boundary,
        object_a=obj_a or _make_obj(25544, "ISS (ZARYA)", SatelliteCategory.ISS),
        object_b=obj_b or _make_obj(33761, "COSMOS 2251 DEB", SatelliteCategory.DEBRIS),
    )


def _make_summary(dataset_id: str = "ds-test", completeness: ScreeningCompleteness = ScreeningCompleteness.COMPLETE) -> ScreeningSummary:
    return ScreeningSummary(
        screening_id="scr-1",
        dataset_id=dataset_id,
        screening_mode=ScreeningMode.SATELLITES_VS_DEBRIS,
        start_time_utc=BASE_REF,
        end_time_utc=BASE_REF + timedelta(hours=24),
        generated_at_utc=BASE_REF,
        evaluation_reference_time_utc=BASE_REF,
        horizon_hours=24.0,
        coarse_step_seconds=60,
        threshold_km=15.0,
        result_limit=100,
        available_objects=10,
        selected_objects=10,
        filtered_out_objects=0,
        eligible_pairs=9,
        fully_screened_pairs=9,
        partially_screened_pairs=0,
        skipped_pairs=0,
        failed_objects=0,
        failed_propagation_samples=0,
        candidate_intervals=0,
        subdivided_intervals=0,
        unresolved_intervals=0,
        refinement_failures=0,
        total_events_detected=0,
        retained_events=0,
        returned_events=0,
        is_truncated=False,
        computation_time_ms=10.0,
        data_source_status="live",
        freshness=DataFreshness.FRESH,
        offline_mode=False,
        reference_time_mode="explicit",
        completeness=completeness,
    )


class TestRiskScoringMathematics:
    def test_zero_small_large_separation_and_velocity_extremes(self):
        r_zero = risk_service.assess_conjunction(
            _make_event(sep_km=0.0, rel_speed_km_s=0.0, time_until_sec=0.0),
            screening_completeness=ScreeningCompleteness.COMPLETE,
        )
        assert r_zero.risk_score == 90.0
        assert r_zero.risk_classification == RiskLevel.CRITICAL
        assert r_zero.score_contributions.separation_score == 75.0
        assert r_zero.score_contributions.urgency_score == 15.0
        assert r_zero.score_contributions.relative_velocity_score == 0.0

        r_zero_72h = risk_service.assess_conjunction(
            _make_event(sep_km=0.0, rel_speed_km_s=0.0, time_until_sec=72.0 * 3600.0),
            screening_completeness=ScreeningCompleteness.COMPLETE,
        )
        assert r_zero_72h.risk_score >= 75.0
        assert r_zero_72h.risk_classification == RiskLevel.CRITICAL

        r_50_imminent = risk_service.assess_conjunction(
            _make_event(sep_km=50.0, rel_speed_km_s=15.0, time_until_sec=0.0),
            screening_completeness=ScreeningCompleteness.COMPLETE,
        )
        assert r_50_imminent.risk_classification == RiskLevel.LOW
        assert r_50_imminent.risk_score < 1e-4

        r_100_imminent = risk_service.assess_conjunction(
            _make_event(sep_km=100.0, rel_speed_km_s=15.0, time_until_sec=0.0),
            screening_completeness=ScreeningCompleteness.COMPLETE,
        )
        assert r_100_imminent.risk_classification == RiskLevel.LOW
        assert r_100_imminent.risk_score == 0.0

        r_micro = risk_service.assess_conjunction(
            _make_event(sep_km=1e-6, rel_speed_km_s=15.5, time_until_sec=1.0),
            screening_completeness=ScreeningCompleteness.COMPLETE,
        )
        assert 95.0 < r_micro.risk_score <= 100.0
        assert r_micro.risk_classification == RiskLevel.CRITICAL

    def test_multidimensional_grid_monotonicity_and_reconciliation(self):
        seps = [0.0, 0.25, 0.75, 1.5, 3.0, 7.0, 15.0, 40.0]
        leads = [0.0, 300.0, 3600.0, 12 * 3600.0, 48 * 3600.0]
        speeds = [0.0, 2.0, 6.0, 14.0]

        for t in leads:
            for v in speeds:
                prev = float("inf")
                for s in seps:
                    res = risk_service.assess_conjunction(_make_event(sep_km=s, rel_speed_km_s=v, time_until_sec=t))
                    assert res.risk_score < prev or (prev == 0.0 and res.risk_score == 0.0)
                    c = res.score_contributions
                    assert abs((c.separation_score + c.urgency_score + c.relative_velocity_score) - res.risk_score) <= 1e-3
                    prev = res.risk_score

        for s in [0.0, 0.5, 2.0, 5.0]:
            for v in speeds:
                prev = float("inf")
                for t in leads:
                    res = risk_service.assess_conjunction(_make_event(sep_km=s, rel_speed_km_s=v, time_until_sec=t))
                    assert res.risk_score < prev
                    prev = res.risk_score

        for s in [0.0, 0.5, 2.0, 5.0]:
            for t in leads:
                prev = -1.0
                for v in speeds:
                    res = risk_service.assess_conjunction(_make_event(sep_km=s, rel_speed_km_s=v, time_until_sec=t))
                    assert res.risk_score > prev
                    prev = res.risk_score

    def test_classification_threshold_boundaries_and_rounding_consistency(self):
        assert risk_service._classify_risk_level(24.9999) == RiskLevel.LOW
        assert risk_service._classify_risk_level(25.0) == RiskLevel.MODERATE
        assert risk_service._classify_risk_level(49.9999) == RiskLevel.MODERATE
        assert risk_service._classify_risk_level(50.0) == RiskLevel.HIGH
        assert risk_service._classify_risk_level(74.9999) == RiskLevel.HIGH
        assert risk_service._classify_risk_level(75.0) == RiskLevel.CRITICAL

        for thr in (25.0, 50.0, 75.0):
            sep_below = -2.5 * math.log((thr - 0.0002) / 80.0)
            sep_above = -2.5 * math.log((thr + 0.0002) / 80.0)
            ev_b = _make_event(sep_km=sep_below, rel_speed_km_s=5.0, time_until_sec=10000.0 * 3600.0)
            ev_a = _make_event(sep_km=sep_above, rel_speed_km_s=5.0, time_until_sec=10000.0 * 3600.0)
            rb = risk_service.assess_conjunction(ev_b)
            ra = risk_service.assess_conjunction(ev_a)
            assert rb.risk_classification == risk_service._classify_risk_level(rb.risk_score)
            assert ra.risk_classification == risk_service._classify_risk_level(ra.risk_score)

    def test_exact_tca_past_tca_and_inconsistent_temporal_metadata(self):
        r_now = risk_service.assess_conjunction(
            _make_event(sep_km=1.0, rel_speed_km_s=10.0, time_until_sec=0.0, has_passed=False),
            screening_completeness=ScreeningCompleteness.COMPLETE,
        )
        assert r_now.is_past_conjunction is False
        assert r_now.score_contributions.urgency_score > 0.0
        assert r_now.assessment_reference_time_utc == r_now.tca_utc

        r_past = risk_service.assess_conjunction(
            _make_event(sep_km=1.0, rel_speed_km_s=10.0, time_until_sec=-1200.0, has_passed=True),
            screening_completeness=ScreeningCompleteness.COMPLETE,
        )
        assert r_past.is_past_conjunction is True
        assert r_past.score_contributions.urgency_score == 0.0
        assert r_past.recommended_priority == "historical_review"
        assert r_past.recommended_action.action_code == "historical_review"
        assert r_past.risk_score < r_now.risk_score

        with pytest.raises(InvalidParametersError):
            risk_service.assess_conjunction(_make_event(time_until_sec=100.0, has_passed=True))
        with pytest.raises(InvalidParametersError):
            risk_service.assess_conjunction(_make_event(time_until_sec=-100.0, has_passed=False))


class TestRiskConfidenceActionsAndValidation:
    def test_confidence_aware_actions_across_severity_levels(self):
        ev_low_insuff = _make_event(
            sep_km=30.0,
            rel_speed_km_s=5.0,
            time_until_sec=3600.0,
            obj_b=_make_obj(33761, "DEB", SatelliteCategory.DEBRIS, freshness=DataFreshness.UNKNOWN, source_status="unavailable", age_sec=None),
        )
        r_low = risk_service.assess_conjunction(ev_low_insuff, screening_completeness=ScreeningCompleteness.FAILED)
        assert r_low.risk_classification == RiskLevel.LOW
        assert r_low.data_confidence.confidence_level == DataConfidenceLevel.INSUFFICIENT
        assert r_low.recommended_action.action_code == "verify_data_and_reassess"
        assert r_low.recommended_action.requires_data_verification is True

        ev_crit_insuff = _make_event(
            sep_km=0.1,
            rel_speed_km_s=14.0,
            time_until_sec=1800.0,
            obj_b=_make_obj(33761, "DEB", SatelliteCategory.DEBRIS, freshness=DataFreshness.UNKNOWN, source_status="unavailable", age_sec=None),
        )
        r_crit = risk_service.assess_conjunction(ev_crit_insuff, screening_completeness=ScreeningCompleteness.FAILED)
        assert r_crit.risk_classification == RiskLevel.CRITICAL
        assert r_crit.data_confidence.confidence_level == DataConfidenceLevel.INSUFFICIENT
        assert r_crit.recommended_action.urgency_tier == "immediate"
        assert r_crit.recommended_action.action_code == "immediate_escalation_with_validation"
        assert r_crit.recommended_action.requires_data_verification is True

    def test_missing_epoch_excessive_tolerance_and_unknown_provenance(self):
        ev_no_epoch = _make_event(
            obj_a=_make_obj(25544, "ISS", SatelliteCategory.ISS, epoch_utc=None),
        )
        r_epoch = risk_service.assess_conjunction(ev_no_epoch, screening_completeness=ScreeningCompleteness.COMPLETE)
        assert r_epoch.data_confidence.confidence_level == DataConfidenceLevel.LOW
        assert "object_a.orbital_epoch_utc" in r_epoch.data_confidence.missing_fields

        ev_tol = _make_event(tol_sec=0.25)
        r_tol = risk_service.assess_conjunction(ev_tol, screening_completeness=ScreeningCompleteness.COMPLETE)
        assert r_tol.data_confidence.confidence_level == DataConfidenceLevel.LOW
        assert any("tolerance" in u.lower() for u in r_tol.data_confidence.uncertainty_factors)

        ev_prov = _make_event(
            obj_b=_make_obj(33761, "DEB", SatelliteCategory.DEBRIS, source_status="unverified_mirror"),
        )
        r_prov = risk_service.assess_conjunction(ev_prov, screening_completeness=ScreeningCompleteness.COMPLETE)
        assert r_prov.data_confidence.confidence_level == DataConfidenceLevel.INSUFFICIENT

    def test_extreme_finite_and_invalid_config_weights(self):
        with (
            patch.object(config, "RISK_WEIGHT_SEPARATION", 1e308),
            patch.object(config, "RISK_WEIGHT_URGENCY", 1e308),
            patch.object(config, "RISK_WEIGHT_VELOCITY", 1e308),
        ):
            r_ext = risk_service.assess_conjunction(_make_event(sep_km=0.0, rel_speed_km_s=10.0, time_until_sec=0.0))
            assert r_ext.risk_score >= 75.0
            assert r_ext.score_contributions.separation_weight == 75.0

        with (
            patch.object(config, "RISK_WEIGHT_SEPARATION", 10.0),
            patch.object(config, "RISK_WEIGHT_URGENCY", 80.0),
            patch.object(config, "RISK_WEIGHT_VELOCITY", 10.0),
        ):
            r_dom = risk_service.assess_conjunction(_make_event(sep_km=50.0, rel_speed_km_s=15.0, time_until_sec=0.0))
            assert r_dom.risk_classification == RiskLevel.LOW
            assert r_dom.score_contributions.separation_weight == 75.0

        with patch.object(config, "RISK_WEIGHT_SEPARATION", float("nan")):
            with pytest.raises(InvalidParametersError):
                risk_service.assess_conjunction(_make_event())

    def test_invalid_physical_inputs_raise_without_clamping(self):
        for bad_ev in (
            _make_event().model_copy(update={"minimum_separation_km": float("nan")}),
            _make_event().model_copy(update={"relative_speed_km_s": float("inf")}),
            _make_event().model_copy(update={"minimum_separation_km": -0.1}),
            _make_event().model_copy(update={"time_until_tca_seconds": float("nan")}),
            _make_event(obj_a=_make_obj(25544, "ISS", SatelliteCategory.ISS, age_sec=float("inf"))),
        ):
            with pytest.raises(InvalidParametersError):
                risk_service.assess_conjunction(bad_ev)

    def test_batch_validation_dataset_mismatch_duplicates_and_upcoming_vs_past(self):
        ev_up = _make_event(event_id="up-1", dataset_id="ds-A", sep_km=1.2, rel_speed_km_s=8.0, time_until_sec=3600.0)
        ev_past = _make_event(
            event_id="past-1", dataset_id="ds-A", sep_km=0.05, rel_speed_km_s=14.0, time_until_sec=-300.0, has_passed=True
        )
        summary_a = _make_summary(dataset_id="ds-A")

        batch = risk_service.assess_conjunctions_batch([ev_past, ev_up], summary=summary_a)
        assert [a.event_id for a in batch.assessments] == ["up-1", "past-1"]
        assert batch.summary.upcoming_conjunctions_count == 1
        assert batch.summary.past_conjunctions_count == 1
        assert batch.summary.highest_upcoming_risk_event_id == "up-1"
        assert batch.summary.highest_risk_event_id == "past-1"

        with pytest.raises(InvalidParametersError, match="dataset_id"):
            risk_service.assess_conjunctions_batch([ev_up], summary=_make_summary(dataset_id="ds-OTHER"))

        with pytest.raises(InvalidParametersError, match="Duplicate"):
            risk_service.assess_conjunctions_batch([ev_up, ev_up], summary=summary_a)

        empty = risk_service.assess_conjunctions_batch([], summary=_make_summary(completeness=ScreeningCompleteness.PARTIAL))
        assert empty.summary.total_assessed == 0
        assert empty.summary.screening_completeness == ScreeningCompleteness.PARTIAL

        json.dumps(batch.model_dump(mode="json"), allow_nan=False)
