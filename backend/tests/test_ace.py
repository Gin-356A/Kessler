"""Adaptive admission, GPU correctness and recovery. All orbital data is offline."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from app.services import compute_engine as engine, compute_cuda as cuda
from app.services import collision_service as cs
from tests.test_snapshot_lifecycle import dataset, screen, request_for, router, SecondaryScreeningRequest, secondary_screening_service
from benchmarks.hybrid import START, catalog, ScreeningMode, DataSourceStatus, risk_service


def test_window_budget_and_reserve(monkeypatch):
    monkeypatch.setattr(engine.config, "COLLISION_RAM_HEADROOM_MB", 1024)
    fixed, small = engine.screen_memory(360, 32400, 16, 600, 256)
    assert fixed + small <= 88
    fixed, streamed = engine.screen_memory(2000, 1999000, 4321, 1400, 256)
    assert 0 < streamed < 256 and fixed + streamed <= 376
    with pytest.raises(ValueError, match="RAM"):
        engine.screen_memory(2000, 1999000, 4321, 1024, 256)


def test_ollama_contention_and_release():
    @engine.coordinated("simulation", RuntimeError)
    def simulate():
        with engine.ollama_slot() as ok:
            assert not ok
    with engine.ollama_slot() as ok:
        assert ok and engine.status()["ollama_active"]
        with pytest.raises(cuda.Unavailable, match="busy"):
            engine.probe()
        with pytest.raises(RuntimeError, match="busy"):
            simulate(_sentinel=True)
    simulate()
    assert not engine.status()["ollama_active"] and engine._reserved == 0


def test_recheck_vram_after_admission(monkeypatch):
    gpu = cuda.Accelerator()
    gpu.info["cuda"] = "verified"
    readings = iter([1500, 160])
    monkeypatch.setattr(cuda.metrics, "device", lambda bus: {"free_vram_mib": next(readings)})
    monkeypatch.setattr(gpu, "_batch", lambda kind, a, *args: np.ones(len(a), bool))
    monkeypatch.setattr(engine, "accelerator", gpu)
    job = engine.Job("collision", "gpu")
    a = np.zeros(160000, "i")
    assert job.mask("shell", a, a, np.zeros(1), np.ones(1)) is None
    assert "VRAM" in job.reason and not gpu.lock.locked()


def test_smaller_batch_retry(monkeypatch):
    gpu = cuda.Accelerator()
    gpu.info["cuda"] = "verified"
    gpu.cp = SimpleNamespace(cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=MemoryError)))
    gpu.pool = SimpleNamespace(free_all_blocks=lambda: None, used_bytes=lambda: 0, total_bytes=lambda: 0)
    monkeypatch.setattr(gpu, "_budget", lambda: 1024*1024)
    monkeypatch.setattr(engine, "accelerator", gpu)
    calls = []
    def attempt(kind, a, *args):
        calls.append(len(a))
        if len(a) > 4:
            raise MemoryError
        return np.ones(len(a), bool)
    monkeypatch.setattr(gpu, "_batch", attempt)
    job = engine.Job("collision", "gpu")
    a = np.zeros(16, "i")
    assert job.mask("shell", a, a, np.zeros(1), np.ones(1)).all()
    assert calls == [16, 8, 4, 4, 4, 4] and job.retries == 2


@pytest.mark.skipif(os.getenv("KESSLER_TEST_CUDA") != "1", reason="Requires CUDA")
def test_cuda_screen_and_secondary_parity(monkeypatch):
    gpu = cuda.Accelerator()
    monkeypatch.setattr(engine, "accelerator", gpu)
    gpu.execute()
    rng = np.random.default_rng(2026)
    pos = rng.normal(size=(64, 401, 3))
    primary = np.zeros((401, 3))
    pad = np.ones(400)
    pos[0] = [1., 0., 0.]
    pos[1] = [np.nextafter(1., 2.), 0., 0.]
    job = engine.Job("screen_finalist_secondary_conjunctions", "gpu")
    mask = job.mask("chord", pos, primary, pad, None)
    assert mask is not None, job.reason
    expected = cuda.reference("chord", pos, primary, pad, None, 0., np.arange(mask.size))
    np.testing.assert_array_equal(mask.ravel(), expected)
    assert job.kernel_ms > 0 and gpu.pool.total_bytes() == 0

    records = catalog(100)
    pairs = [(i, j) for i in range(50) for j in range(50, 100)]
    signatures = []
    for mode in ("cpu", "gpu"):
        monkeypatch.setattr(engine, "requested", lambda: mode)
        # Preinitialized CUDA with pressure on the host. Never increase real free RAM.
        actual = engine.metrics.memory
        with monkeypatch.context() as low:
            low.setattr(engine.metrics, "memory", lambda: (15710, min(actual()[1], 680)))
            summary, events, complete = cs._run_screening_core(
                ScreeningMode.SATELLITES_VS_DEBRIS, START, START, "explicit", .25, 60, 5.,
                None, None, records, pairs, len(records), 0, [],
                {r.category: DataSourceStatus.PERSISTED for r in records},
                DataSourceStatus.PERSISTED, False, True, cs.compute_dataset_id(records))
        assert complete and events and summary.fully_screened_pairs == len(pairs)
        if mode == "gpu":
            assert "distance" in summary.compute["stages"], summary.compute
        signatures.append([(e.event_id, e.dataset_id, e.tca_utc, e.minimum_separation_km,
                            e.relative_velocity_gcrs_km_s,
                            risk_service.assess_conjunction(e, summary.completeness, START).risk_classification)
                           for e in events])
    assert signatures[0] == signatures[1]


def test_cuda_initialization_can_share_smaller_window(monkeypatch):
    monkeypatch.setattr(engine, "requested", lambda: "gpu")
    monkeypatch.setattr(engine.metrics, "memory", lambda: (15710, 1750))
    monkeypatch.setattr(engine.config, "COLLISION_RAM_HEADROOM_MB", 1024)
    monkeypatch.setitem(engine.accelerator.info, "cuda", "unprobed")

    @engine.coordinated("collision", RuntimeError)
    def run(selected, pairs, horizon_hours, step_seconds):
        job = engine.current()
        assert not job.disabled and job.host_budget_mib <= 1750 - 1024
        assert job.workspace_mib < 256
        return SimpleNamespace(completeness=cs.ScreeningCompleteness.COMPLETE), [], True

    run(range(2000), range(1999000), 72, 60)


@pytest.mark.skipif(os.getenv("KESSLER_TEST_CUDA") != "1", reason="Requires CUDA")
def test_critical_maneuver_secondary_cpu_cuda(dataset, monkeypatch):
    monkeypatch.setattr(engine, "requested", lambda: "cpu")
    event = min(screen(dataset).events, key=lambda e: e.minimum_separation_km)
    result = router.optimize_maneuver(request_for(event))
    try:
        request = SecondaryScreeningRequest(
            finalist_ref_id=result.finalist_references[0].finalist_ref_id, screening_horizon_hours=6)
        baseline = router.secondary_screen(request)
        secondary_screening_service.clear_secondary_screening_cache()
        monkeypatch.setattr(engine, "requested", lambda: "gpu")
        actual = router.secondary_screen(request)
        job = engine.status()["last"]
        assert "chord" in job["stages"], job
        assert actual.completeness == baseline.completeness == cs.ScreeningCompleteness.COMPLETE
        assert actual.dataset_id == event.dataset_id
        assert actual.final_status == baseline.final_status
        assert actual.original_encounter_comparison == baseline.original_encounter_comparison
        assert actual.secondary_encounters == baseline.secondary_encounters
        assert actual.coverage.fully_assessed_objects == baseline.coverage.fully_assessed_objects
    finally:
        secondary_screening_service.release_public_result(result.result_id)


def test_scheduled_monitor_yields_to_manual_but_not_repeated_chat():
    import threading
    stop = threading.Event()
    with engine.monitor_turn(stop):
        with engine.ollama_slot() as admitted:
            assert not admitted
        @engine.coordinated("simulation", RuntimeError)
        def manual():
            return True
        assert manual()
    with engine.ollama_slot() as admitted:
        assert admitted
    assert engine._monitor_pending == 0
