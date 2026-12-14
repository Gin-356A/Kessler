from collections import OrderedDict
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.services import collision_service as cs, compute_engine as engine, compute_cuda as cuda
from app.services.compute_cuda import Accelerator, Unavailable


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "_preferences", tmp_path / "compute.json")
    monkeypatch.setattr(engine, "_profiles", OrderedDict())
    monkeypatch.setattr(engine, "_last", None)
    monkeypatch.setattr(config, "COMPUTE_MODE", "auto")
    monkeypatch.setattr(config, "KESSLER_DEMO_ACCESS_CODE", "")
    monkeypatch.setattr(config, "COMPUTE_ADMIN", "controlled-test")
    monkeypatch.setattr(config, "COMPUTE_JOBS", 2)


def test_cpu_startup_and_invalid_settings():
    env = dict(os.environ, KESSLER_COMPUTE_MODE="gpu", KESSLER_GPU_MIB="99999")
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules["cupy"] = None
from app.main import app
from app.services.compute_engine import status
assert status()["mode"] == "cpu" and status()["invalid"]
assert status()["cuda"] == "unprobed"
"""], check=True, timeout=40, env=env)


def test_api_authorization_persistence_and_rollback(monkeypatch):
    admin = {"X-Kessler-Compute-Admin": "controlled-test"}
    client = TestClient(app)
    path = "/api/compute/mode"
    assert client.post(path, json={"mode":"cpu"}).status_code == 403
    for invalid in [{"mode":"unknown"}, {"mode":"gpu", "budget":999999}]:
        assert client.post(path, headers=admin, json=invalid).status_code == 422
    for mode in ("gpu", "hybrid", "auto", "cpu"):
        response = client.post(path, headers=admin, json={"mode":mode})
        assert response.status_code == 200 and response.json()["mode"] == mode
        assert engine.requested() == mode and "controlled-test" not in response.text
    with patch.object(engine.accelerator, "execute", side_effect=AssertionError):
        assert client.post("/api/compute/probe", headers=admin).status_code == 409
        assert client.get("/api/compute/status").status_code == 200
    monkeypatch.setattr(config, "COMPUTE_MODE", "cpu")
    assert client.post(path, headers=admin, json={"mode":"gpu"}).status_code == 409
    assert engine.requested() == "cpu"


def test_circuit_breaker_and_missing_cupy(monkeypatch):
    # Isolate driver failure handling from the host's live memory guard.
    monkeypatch.setattr(cuda.metrics, "memory", lambda: (8192, 4096))
    gpu = Accelerator()
    gpu.info["cupy"] = False
    with pytest.raises(Unavailable, match="CuPy unavailable"):
        gpu.execute()
    gpu.retry = 0
    with patch.object(gpu, "_initialize", side_effect=RuntimeError("sensitive detail")) as init:
        for _ in range(3):
            with pytest.raises(Unavailable, match="CUDA RuntimeError"):
                gpu.execute()
        assert init.call_count == 1 and gpu.status()["cooldown_s"] > 30
    assert "sensitive" not in str(gpu.status())
    assert not gpu.lock.locked()


def test_memory_pressure_and_exclusion(monkeypatch):
    gpu = Accelerator()
    for reading in ({"free_vram_mib": 100}, {"temperature_c": 90}):
        with patch.object(cuda.metrics, "device", return_value=reading), pytest.raises(Unavailable):
            gpu._budget()
    with gpu.lock, pytest.raises(Unavailable, match="busy"):
        gpu.execute()
    with patch.object(cuda.metrics, "device", return_value={"free_vram_mib": 1024}):
        assert gpu._budget() <= 256 * cuda.MIB


def test_shared_capacity_nested_admission_and_snapshot(monkeypatch):
    monkeypatch.setattr(config, "COMPUTE_JOBS", 1)
    entered, finish = threading.Event(), threading.Event()

    @engine.coordinated("secondary", RuntimeError)
    def nested():
        entered.set()
        assert finish.wait(3)
        return engine.current().mode

    @engine.coordinated("optimization", RuntimeError)
    def outer():
        return nested()

    with ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(outer)
        assert entered.wait(2)
        engine.save("cpu")
        with pytest.raises(RuntimeError, match="busy"):
            outer(_sentinel=True)
        finish.set()
        assert run.result(timeout=4) == "auto"
    assert outer() == "cpu"
    with patch.object(engine.metrics, "memory", return_value=(1000, 5)), pytest.raises(RuntimeError):
        outer()
    assert not engine.status()["active"] and engine._reserved == 0


def test_auto_requires_measured_parity_and_hybrid_threshold(monkeypatch):
    key = (500, 62500)
    for mode, duration in [("cpu", 15), ("cpu+cuda", 10)] * 2:
        job = engine.Job("collision", "auto", state="complete", engine=mode, duration_ms=duration)
        job.profile = key
        job.signature = b"equal"
        engine.record(job)
    assert engine.qualifies(key) and not engine.qualifies((40, 400))
    job.signature = b"different"
    engine.record(job)
    assert not engine.qualifies(key)
    monkeypatch.setitem(engine.accelerator.info, "cuda", "verified")
    arr = np.array([0])
    monkeypatch.setattr(config, "COMPUTE_MIN_ELEMENTS", 2)
    with patch.object(engine.accelerator, "execute", return_value=arr) as execute:
        for mode in ("cpu", "auto", "hybrid"):
            assert engine.Job("collision", mode).mask("shell", arr, arr, arr, arr) is None
        execute.assert_not_called()
        for mode in ("auto", "hybrid", "gpu"):
            job = engine.Job("collision", mode)
            job.qualified = True
            assert job.mask("shell", np.repeat(arr, 2), arr, arr, arr) is arr
            assert job.engine == "cpu+cuda"


def broad(mode, algorithm="reference", cancel=None):
    # Analytic crossing between samples, exact boundary, outside and invalid transition.
    p = np.zeros((6, 3, 3))
    p[:, :, 0] = 7000
    p[1, :, 1] = [-30, 30, 90]
    p[2:, :, 1] = np.array([5., 5.000001, 2000., 4.])[:, None]
    v = np.zeros_like(p)
    v[1, :, 1] = 1
    p[-1, -1] = np.nan
    pairs = [(0, i) for i in range(1, 6)]
    candidates, evaluated = [], [0]
    flags = [np.zeros(len(pairs), bool) for _ in range(4)]

    @engine.coordinated("collision", RuntimeError)
    def run(cancel_event=None):
        from types import SimpleNamespace
        interrupted = cs._broad_phase_screen_window(
            pairs, p, v, np.isfinite(p).all(axis=2), np.array([60.,60.]), 0, 5., 2, candidates,
            *flags[:3], evaluated, flags[-1], broadphase_mode=algorithm, cancel_event=cancel_event)
        return SimpleNamespace(completeness=cs.ScreeningCompleteness.PARTIAL if interrupted else
                               cs.ScreeningCompleteness.COMPLETE), candidates, not interrupted

    with patch.object(engine, "requested", return_value=mode):
        result, _, _ = run(cancel_event=cancel)
    return (candidates, evaluated, [f.tolist() for f in flags]), result.compute


@pytest.mark.parametrize("failure", [MemoryError, RuntimeError, Unavailable])
def test_whole_batch_replay_after_failure(failure):
    cpu, _ = broad("cpu")
    gpu = Accelerator()
    gpu.info["cuda"] = "verified"
    with patch.object(engine, "accelerator", gpu), patch.object(gpu, "_batch", side_effect=failure("simulated")) as fn:
        actual, info = broad("gpu")
        assert actual == cpu and info["engine"] == "cpu" and info["reason"]
        assert fn.call_count == 1 and not gpu.lock.locked()


def test_cancellation_and_timeout_release():
    cancel = threading.Event()
    cancel.set()
    _, info = broad("gpu", cancel=cancel)
    assert info["state"] == "cancelled" and engine.status()["last"]["state"] == "cancelled"
    job = engine.Job("collision", "gpu")
    job.deadline = 0
    with patch.object(engine.accelerator, "execute", side_effect=Unavailable("OOM")), pytest.raises(cuda.Interrupted):
        job.mask("shell", [0], [1], None, None)
    assert not engine._active


@pytest.mark.skipif(os.getenv("KESSLER_TEST_CUDA") != "1", reason="Explicit CUDA test only")
def test_real_cuda_boundary_and_candidate_parity(monkeypatch):
    gpu = Accelerator()
    monkeypatch.setattr(engine, "accelerator", gpu)
    gpu.execute()
    assert gpu.info["cuda"] == "verified"
    a = np.zeros(5, "i")
    b = np.arange(1, 6, dtype="i")
    p = np.zeros((6, 2, 3))
    p[1:, :, 0] = np.array([5., np.nextafter(5., 0.), np.nextafter(5., 6.), np.inf, np.nan])[:, None]
    out = gpu.execute(engine.Job("collision", "gpu"), "distance", a, b, p, np.full((5,1), 25.))
    assert out.ravel().tolist() == [True, True, False, False, False]
    bounds = engine.Reach(np.zeros((6, 2)), np.full((6, 1), 7000.), np.array([60.]),
                          6371., 0., 0.)
    fused = gpu.execute(engine.Job("collision", "gpu"), "distance", a, b, p, bounds, 5.)
    np.testing.assert_array_equal(fused, out)
    assert not gpu._resident and gpu.pool.used_bytes() == 0
    for algo in ("reference", "ckdtree"):
        cpu, _ = broad("cpu", algo)
        actual, info = broad("gpu", algo)
        assert info["engine"] == "cpu+cuda" and not info["reason"]
        assert actual == cpu
        assert (0, 0, 0, False) in cpu[0] and (1, 0, 0, False) in cpu[0]
    assert gpu.pool.total_bytes() == 0
    # A real CuPy allocator rejection, without pressuring the physical device.
    gpu.pool.set_limit(size=512)
    cpu, _ = broad("cpu")
    replay, info = broad("gpu")
    assert replay == cpu and info["engine"] == "cpu" and "OutOfMemory" in info["reason"]
    assert not gpu.lock.locked()
    gpu.retry = 0
    gpu.execute()
    assert gpu.info["cuda"] == "verified"


def test_no_partial_mask_published_and_recovery_after_mid_batch_failure(monkeypatch):
    gpu = Accelerator()
    gpu.info["cuda"] = "verified"
    monkeypatch.setattr(engine, "accelerator", gpu)
    monkeypatch.setattr(gpu, "_budget", lambda: 1024 * 1024)
    # Deliberately split a logical filter into two physical batches.
    a = np.zeros(40000, "i")
    b = np.ones_like(a)
    radii = np.array([10., 14.])
    def simulated(kind, x, *args):
        if len(x) < 20000:
            raise Unavailable("CUDA mask validation failed")
        return np.ones_like(x, dtype=bool)
    monkeypatch.setattr(gpu, "_batch", simulated)
    job = engine.Job("collision", "gpu")
    assert job.mask("shell", a, b, radii, radii, 1.) is None
    assert job.disabled and job.engine == "cpu" and "validation failed" in job.reason
    assert not gpu.lock.locked()


def test_local_controls_reject_forwarded_and_cross_origin(monkeypatch):
    from types import SimpleNamespace
    from fastapi import HTTPException
    from app.routers.compute_router import authorize
    monkeypatch.setattr(config, "COMPUTE_ADMIN", "")
    monkeypatch.setattr(config, "KESSLER_REQUIRE_AUTH", False)
    req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), url=SimpleNamespace(hostname="localhost"),
                          headers={"origin": "http://localhost:5173", "x-kessler-local": "dashboard"})
    authorize(req)
    for key, value in (("origin", "https://example.org"), ("x-forwarded-for", "127.0.0.1")):
        with patch.dict(req.headers, {key:value}), pytest.raises(HTTPException):
            authorize(req)


def test_older_completion_cannot_replace_newer_status(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(cs, "_latest_completed_summary", SimpleNamespace(compute={"sequence":2}))
    with cs._cache_lock:
        cs._publish_latest(SimpleNamespace(compute={"sequence":1}), "old", None)
    assert cs._latest_completed_summary.compute["sequence"] == 2


def test_screen_memory_proportional_headroom_for_single_vs_all():
    from app.services import compute_engine as ce

    # Small Single-vs-All (2,001 pairs, 24h @ 60s) uses 256 MiB headroom and succeeds at 350 MiB free
    fixed, workspace = ce.screen_memory(objects=2002, pairs=2001, times=1441, free=350, limit=256)
    assert fixed > 0 and workspace > 0
    # Still rejects genuinely low host RAM below 256 MiB headroom
    with pytest.raises(ValueError, match="Insufficient host RAM"):
        ce.screen_memory(objects=2002, pairs=2001, times=1441, free=200, limit=256)
    # Multi-pair (>5,000 pairs) still enforces the 512 MiB headroom floor
    with pytest.raises(ValueError, match="Insufficient host RAM"):
        ce.screen_memory(objects=2002, pairs=50_000, times=1441, free=450, limit=256)
