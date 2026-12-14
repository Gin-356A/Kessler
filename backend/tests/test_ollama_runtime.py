import asyncio
import json

import httpx
import pytest

from app.services import compute_engine as ace, ollama_runtime as rt
from app.services.llm_config_service import AIConfigurationError, build_and_validate_ai_settings
from app.services.llm_provider_service import LLMProviderError, OllamaProviderAdapter, StructuredMode


def settings(**overrides):
    return build_and_validate_ai_settings(dict(AI_PROVIDER="ollama", AI_MODEL_ID="test:1",
        AI_ENABLED=True, AI_BASE_URL="http://127.0.0.1:11434", AI_MAX_OUTPUT_TOKENS=128,
        AI_CONTEXT_BUDGET_TOKENS=4096, **overrides))


@pytest.fixture(autouse=True)
def capacity(monkeypatch):
    monkeypatch.setattr(rt, "_lease", None)
    monkeypatch.setattr(rt, "_target", None)
    monkeypatch.setattr(rt, "_last", {})
    monkeypatch.setattr(rt.metrics, "memory", lambda: (16000, 8000))
    monkeypatch.setattr(rt.metrics, "device", lambda _: {"free_vram_mib": 4000})


def test_preferences_and_pressure(monkeypatch):
    for value, expected in (("cpu", 0), ("full", 99), ("auto", None), ("17", 17)):
        s = settings(AI_OLLAMA_NUM_GPU=value, AI_OLLAMA_NUM_CTX="3072")
        assert (s.ollama_num_gpu, s.context_budget_tokens) == (expected, 3072)
    with pytest.raises(AIConfigurationError):
        settings(AI_OLLAMA_NUM_GPU="invalid")
    assert rt.plan(2400*rt.MIB, 4096, None, None)[0] == 99
    with monkeypatch.context() as low:
        low.setattr(rt.metrics, "memory", lambda: (16000, 1300))
        with pytest.raises(LLMProviderError, match="model loading"):
            rt.plan(2400*rt.MIB, 4096, None, None)
    monkeypatch.setattr(rt.metrics, "device", lambda _: {})
    assert rt.plan(2400*rt.MIB, 4096, 99, None)[0] == 0
    monkeypatch.setattr(rt.metrics, "memory", lambda: (16000, 1200))
    with pytest.raises(LLMProviderError):
        rt.plan(2400*rt.MIB, 4096, None, None)
    assert [rt.placement(dict(size=20, size_vram=n)) for n in (0, 10, 20)] == ["CPU", "partial GPU", "full GPU"]


def test_cancellation_oom_and_context():
    async def run():
        calls = []
        started = asyncio.Event()

        async def handler(request):
            if request.url.path == "/api/ps":
                return httpx.Response(200, json={"models": []})
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "test:1", "size": 2400*rt.MIB}]})
            body = json.loads(request.content)
            assert not body["truncate"] and not body["shift"]
            calls.append((body["options"]["num_ctx"], body["options"]["num_gpu"]))
            if len(calls) == 1:
                started.set()
                await asyncio.Event().wait()
            if len(calls) == 2:
                return httpx.Response(500, json={"error": "CUDA out of memory"})
            return httpx.Response(200, json={"done": True, "message": {"content": "ok"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            def ask(n):
                return OllamaProviderAdapter().generate(client, settings(),
                    [{"role": "user", "content": "a"*n}], {}, StructuredMode.NONE, 3)
            task = asyncio.create_task(ask(4))
            await asyncio.wait_for(started.wait(), 1)
            with pytest.raises(LLMProviderError):
                await ask(5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert (await ask(3000)).raw_text == "ok"
            assert calls == [(2048, 99), (4096, 99), (4096, 0)]
            assert not ace._ai_active
    asyncio.run(run())


def test_external_reuse_prevents_release(monkeypatch):
    row = dict(name="test:1", digest="abc", expires_at="old", size_vram=1000)
    rt._lease = rt.identity("http://localhost:11434", row)
    row["expires_at"] = "new"
    calls = []
    def handler(request):
        calls.append(request.method)
        return httpx.Response(200, json={"models": [row]})
    client = httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(rt.httpx, "Client", lambda **kwargs: client)
    rt.reclaim(4096)
    assert calls == ["GET"] and rt._lease is None


def test_slow_teardown_requires_both_confirmations(monkeypatch):
    row = dict(name="test:1", digest="abc", expires_at="original", size_vram=1000)
    rt._lease = rt.identity("http://localhost:11434", row)
    free = iter([1000, 1200, 2300])
    monkeypatch.setattr(rt.metrics, "device", lambda _: {"free_vram_mib": next(free)})
    calls = []

    def handler(request):
        calls.append(request.method)
        if request.method == "POST":
            assert json.loads(request.content) == {"model": "test:1", "keep_alive": 0, "stream": False}
        if len(calls) == 3:
            raise httpx.ReadTimeout("runner lock")
        return httpx.Response(200, json={"models": [row] if len(calls) == 1 else []})

    client = httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(rt.httpx, "Client", lambda **kwargs: client)
    rt.reclaim(1536)
    assert calls == ["GET", "POST", "GET", "GET", "GET"]
    assert rt._last["reason"] == "Idle model released for screening"
    assert not rt._last["loaded"]


def test_cold_read_is_capped_and_warm_read_unchanged():
    async def run():
        reads = []
        resident = []
        async def handler(request):
            path = request.url.path
            row = {"name": "test:1", "size": 1000000, "context_length": 2048,
                   "size_vram": 1000000, "digest": "x", "expires_at": "later"}
            if path == "/api/ps":
                return httpx.Response(200, json={"models": resident})
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [row]})
            reads.append(request.extensions["timeout"]["read"])
            resident[:] = [row]
            return httpx.Response(200, json={"done": True, "message": {"content": "ok"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            for _ in range(2):
                await OllamaProviderAdapter().generate(client,
                    settings(AI_READ_TIMEOUT_SECONDS=1, AI_OLLAMA_COLD_READ_SECONDS=60),
                    [{"role": "user", "content": "hello"}], {}, StructuredMode.NONE, 4)
        assert 1 < reads[0] <= 4 and reads[1] == 1
    asyncio.run(run())
