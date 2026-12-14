"""Loopback Ollama admission and runner leases, serialized by the ACE gate."""
import asyncio
import json
import math
import time
from threading import Lock

import httpx

from app.services import compute_metrics as metrics
from app.services.llm_provider_service import AIErrorCode, LLMProviderError, _read_bounded_json

_lock = Lock()
_last = {}
_lease = None
_target = None
MIB = 1024 ** 2


def record(**values):
    with _lock:
        _last.update(values)


def diagnostics():
    from app.services import llm_service
    with _lock:
        data = dict(_last, queued=llm_service._queued_requests)
        target = _target
    if time.monotonic() > data.pop("valid_until", 0):
        data.update(loaded=None, placement="unknown", actual_ctx=None)
        if target:
            try:
                url, name = target
                with httpx.Client(timeout=.35, trust_env=False) as client:
                    row = model(client.get(url + "/api/ps").raise_for_status().json(), name)
                data.update(loaded=row is not None, placement=placement(row),
                            actual_ctx=(row or {}).get("context_length"))
            except (ValueError, httpx.HTTPError):
                pass
    return data


def model(data, name):
    rows = data.get("models")
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError("Invalid model list")
    return next((r for r in rows if isinstance(r, dict) and
                 r.get("name") in (name, name + ":latest")), None)


def placement(row):
    if row is None:
        return "unloaded"
    size, gpu = row.get("size"), row.get("size_vram")
    if not isinstance(size, int) or not isinstance(gpu, int) or size <= 0 or gpu < 0:
        return "unknown"
    return "full GPU" if gpu >= size else "partial GPU" if gpu else "CPU"


def identity(url, row):
    if row and row.get("digest") and row.get("expires_at"):
        return url, row["name"], row["digest"], row["expires_at"], row.get("context_length")


def observe(row):
    record(loaded=row is not None, placement=placement(row),
           actual_ctx=(row or {}).get("context_length"), valid_until=time.monotonic() + 30)


def defer(reason):
    record(reason=reason)
    raise LLMProviderError(AIErrorCode.INFERENCE_SATURATION, reason, retryable=True, status_code=503)


def plan(size, ctx, preference, resident, owned=False):
    # Weights plus workspace and KV allowance. Leave headroom for the OS and display.
    total = math.ceil(size / MIB) + 256 + math.ceil(ctx / 8)
    ram = metrics.memory()[1] or 0
    device = metrics.device(0) or {}
    free = device.get("free_vram_mib") or 0
    if ram < 768:
        defer("Insufficient free host RAM for Ollama")
    reusable = resident and (resident.get("context_length") or 0) >= ctx
    cool = (device.get("temperature_c") or 0) < 85
    # Even fully offloaded runners page weights through host memory on cold load.
    if not reusable and ram < 512 + math.ceil(size / (2*MIB)):
        defer("Insufficient host RAM for Ollama model loading")
    if reusable and placement(resident) == "full GPU" and preference in (None, 99) and free >= 256 and cool:
        return 99, None
    if owned and resident and not reusable and free:
        free += (resident.get("size_vram") or 0) // MIB
    if preference in (None, 99) and free >= total + 512 and cool:
        return 99, None
    if reusable and placement(resident) == "CPU" and preference == 0:
        return 0, None
    if ram < total + 512:
        defer("Insufficient RAM for safe Ollama fallback or context resize")
    if preference == 0:
        return 0, "CPU configured"
    if free < 768 or (device.get("temperature_c") or 0) >= 85:
        return 0, "GPU unavailable or limited"
    if preference and free >= total + 512:
        return preference, None
    return -1, "Limited VRAM, Ollama automatic placement"


async def chat(client, settings, payload, remaining):
    global _lease, _target
    start = time.monotonic()
    url, name = settings.base_url, settings.model_id
    with _lock:
        _target = url, name
        _last.update(model=name, valid_until=0)
    options = payload["options"]
    limit = settings.context_budget_tokens
    need = len(json.dumps(payload["messages"], ensure_ascii=False).encode()) + 128 + settings.max_output_tokens
    if settings.max_repair_attempts:
        need += 256
    ctx = settings.ollama_num_ctx or (2048 if need <= 2048 <= limit else limit)
    payload.update(truncate=False, shift=False)

    cold = False

    async def request(path, body=None):
        policy = settings
        if body and cold:
            # HTTPX caps each read by remaining_s. The outer deadline covers all attempts.
            policy = settings.model_copy(update={"read_timeout_seconds": max(
                settings.read_timeout_seconds, settings.ollama_cold_read_seconds)})
        return await _read_bounded_json(client, "POST" if body else "GET", url + "/api/" + path,
                                        policy, max(.001, remaining - (time.monotonic() - start)),
                                        json_body=body, allow_retry_on_dispatch=True)

    async def lookup(path):
        try:
            return model((await request(path))[1], name)
        except ValueError:
            defer("Ollama model metadata unavailable")

    try:
        async with asyncio.timeout(remaining):
            before = await lookup("ps")
            observe(before)
            owned = before is None or (_lease is not None and identity(url, before) == _lease)
            if before and not owned and (before.get("context_length") or 0) < ctx:
                defer("An external runner has insufficient context. Retry after it becomes idle.")
            if owned and before and not settings.ollama_num_ctx:
                ctx = max(ctx, min(limit, before.get("context_length") or 0))
            cold = not before or (before.get("context_length") or 0) < ctx
            info = await lookup("tags") if cold else before
            if not info:
                raise LLMProviderError(AIErrorCode.MODEL_UNAVAILABLE, "Ollama model unavailable")
            size = info.get("size")
            if not isinstance(size, int) or size <= 0:
                defer("Ollama model size unavailable")
            gpu, reason = plan(size, ctx, settings.ollama_num_gpu, before, owned)
            _lease = None
            options.update(num_ctx=ctx, num_gpu=gpu)
            record(model=name, cold=cold, configured_ctx=settings.ollama_num_ctx or limit, ctx=ctx, gpu=gpu, reason=reason)
            try:
                result = await request("chat", payload)
            except LLMProviderError as exc:
                if exc.code != AIErrorCode.PROVIDER_SERVER_ERROR or not gpu or not any(
                        s in str(exc).lower() for s in ("out of memory", "cuda", "allocation failed")):
                    raise
                plan(size, ctx, 0, None)
                cold = True
                options["num_gpu"] = 0
                record(gpu=0, reason="GPU allocation failed, CPU retry")
                result = await request("chat", payload)
            body = result[1]
            ns = body.get("eval_duration")
            count = body.get("eval_count")
            load = body.get("load_duration")
            record(duration_ms=round((time.monotonic() - start)*1000),
                   load_ms=round(load/1e6) if isinstance(load, int) else None,
                   tps=round(count*1e9/ns, 1) if isinstance(ns, int) and ns > 0 and isinstance(count, int) else None)
            try:
                async with asyncio.timeout(.75):
                    after = await lookup("ps")
                observe(after)
                if owned and settings.ollama_manage_idle and after and after.get("digest") == info.get("digest"):
                    _lease = identity(url, after)
                if after and gpu == 99 and placement(after) != "full GPU":
                    record(reason="Full offload unconfirmed")
            except (LLMProviderError, TimeoutError):
                record(valid_until=0)
            return result
    except TimeoutError as exc:
        raise LLMProviderError(AIErrorCode.TIMEOUT, "Ollama deadline exceeded") from exc


def reclaim(required):
    """Called once under an exclusive heavy job, outside the scheduler mutex."""
    global _lease
    if not _lease:
        return
    url, name, *_ = _lease
    try:
        def free():
            return (metrics.device(0) or {}).get("free_vram_mib") or 0

        if free() >= required:
            return
        with httpx.Client(base_url=url, timeout=.45, trust_env=False) as client:
            def current():
                return model(client.get("api/ps").raise_for_status().json(), name)

            row = current()
            if identity(url, row) != _lease or not row.get("size_vram"):
                _lease = None
                return
            _lease = None
            try:
                client.post("api/generate", json={"model": name, "keep_alive": 0,
                                                  "stream": False}).raise_for_status()
            except httpx.ReadTimeout:
                pass  # Never repeat the unload. Check the observed state below.
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                # Ollama may hold the runner list lock through CUDA teardown.
                try:
                    row = current()
                except httpx.ReadTimeout:
                    continue
                observe(row)
                if not row and free() >= required:
                    record(reason="Idle model released for screening")
                    return
                time.sleep(.1)
        record(reason="Release unconfirmed, ACE will recheck capacity")
    except Exception:
        record(reason="Idle release unavailable", valid_until=0)
