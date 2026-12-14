"""Process-local resource admission and immutable per-calculation policy."""
from contextlib import contextmanager
import functools
import inspect
import math
import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

from app import config
from app.services import compute_metrics as metrics
from app.services.compute_cuda import accelerator, Interrupted, Unavailable, Reach

LARGE_SCREEN = 1_000_000_000
SMALL_SCREEN_MAX_PAIRS = 5_000
MODES = ("auto", "cpu", "gpu", "hybrid")
_preferences = Path(config.KESSLER_CACHE_DB_PATH).parent / "compute-mode.json"
_gate = threading.Condition()
_active = {}
_local = threading.local()
_last = _last_success = None
_ai_active = False
_probing = False
_sequence = 0
_waiting = 0
_monitor_pending = 0
_reserved = 0
_profiles = OrderedDict()


def screen_memory(objects, pairs, times, free, limit):
    """MiB for resident buffers plus a CPU-replayable propagation window."""
    large = pairs * (times - 1) > LARGE_SCREEN
    small = (not large) and pairs <= SMALL_SCREEN_MAX_PAIRS
    headroom = config.COLLISION_RAM_HEADROOM_MB if large else (256 if small else 512)
    fixed = 12 + math.ceil((pairs * 48 + objects * 1024) / metrics.MIB)
    if large:
        fixed += math.ceil((config.COLLISION_MAX_CANDIDATE_INTERVALS * 160
                            + config.COLLISION_MAX_STORED_EVENTS * 8192) / metrics.MIB)
    step = objects * 256 + min(pairs, config.COLLISION_PAIR_BATCH_SIZE) * 96
    minimum = min(limit, 8 + math.ceil((pairs * 8 + 2 * step) / metrics.MIB))
    wanted = min(limit, 8 + math.ceil((pairs * 8 + times * step) / metrics.MIB))
    if free is None:
        if large:
            raise ValueError("Available RAM unknown for large screening.")
        return fixed, wanted
    usable = free - headroom - fixed
    if usable < minimum:
        raise ValueError(f"Insufficient host RAM: {free} MiB free, need {headroom + fixed + minimum} MiB including reserve.")
    return fixed, min(usable, wanted)


@contextmanager
def ollama_slot():
    """Do not block the event loop while manual compute owns the device."""
    global _ai_active
    with _gate:
        admitted = not (_ai_active or _probing or _waiting or _monitor_pending or _active or accelerator.lock.locked())
        if admitted:
            _ai_active = True
    try:
        yield admitted
    finally:
        if admitted:
            with _gate:
                _ai_active = False
                _gate.notify_all()


@contextmanager
def monitor_turn(stop):
    """Let a scheduled scan follow active inference without taking a manual slot."""
    global _monitor_pending
    with _gate:
        _monitor_pending += 1
    try:
        until = time.monotonic() + config.COLLISION_QUEUE_TIMEOUT_SECONDS
        with _gate:
            while _ai_active and not stop.is_set():
                remaining = until - time.monotonic()
                if remaining <= 0:
                    break
                _gate.wait(min(.2, remaining))
        yield
    finally:
        with _gate:
            _monitor_pending -= 1
            _gate.notify_all()


def probe():
    global _probing
    with _gate:
        if _ai_active or _probing or _active or _waiting:
            raise Unavailable("Compute capacity busy")
        _probing = True
    try:
        accelerator.execute()
    finally:
        with _gate:
            _probing = False
            _gate.notify_all()


def record(job):
    # Match complete, isolated runs only. A single noisy win cannot qualify Auto.
    key = getattr(job, "profile", None)
    if job.reused_states or not job.signature or key is None or job.state != "complete" or job.disabled or job.contended:
        return
    samples = _profiles.setdefault(key, {"cpu": [], "cpu+cuda": []})
    series = samples[job.engine]
    series.append((job.duration_ms, job.signature))
    del series[:-3]
    _profiles.move_to_end(key)
    if len(_profiles) > 32:
        _profiles.popitem(last=False)


def qualifies(key):
    with _gate:
        samples = _profiles.get(key)
        if not samples or min(map(len, samples.values())) < 2:
            return False
        cpu, gpu = samples["cpu"], samples["cpu+cuda"]
        return (len({sig for _, sig in cpu + gpu}) == 1
                and max(t for t, _ in gpu) < min(t for t, _ in cpu))


def requested():
    if config.COMPUTE_MODE != "auto":
        return config.COMPUTE_MODE
    try:
        mode = json.loads(_preferences.read_text(encoding="utf8"))["mode"]
        return mode if mode in MODES else "cpu"
    except FileNotFoundError:
        return "auto"
    except (ValueError, KeyError, TypeError, OSError):
        return "cpu"


def save(mode):
    if mode not in MODES or config.COMPUTE_MODE != "auto":
        raise ValueError("Compute mode locked or invalid")
    _preferences.parent.mkdir(exist_ok=True, parents=True)
    tmp = _preferences.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps({"mode": mode}), encoding="utf8")
        os.replace(tmp, _preferences)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass
class Job:
    kind: str
    mode: str
    sequence: int = 0
    engine: str = "cpu"
    reason: str | None = None
    state: str = "running"
    duration_ms: float = 0
    gpu_batches: int = 0
    kernel_ms: float = 0
    peak_batch: int = 0
    retries: int = 0
    stages: tuple = ()
    host_budget_mib: int = 0
    window_samples: int = 0
    peak_pool_mib: float = 0
    transfer_ms: float = 0
    reused_states: int = 0
    coarse_states: int = 0
    process_cpu_ms: float = 0
    elements: int = 0
    objects: int = 0
    pairs: int = 0

    def __post_init__(self):
        self.overload = RuntimeError
        self.deadline = float("inf")
        self.cancel = None
        self.disabled = False
        self.contended = self.qualified = False
        self.signature = None
        if self.kind not in ("collision", "sentinel", "screen_finalist_secondary_conjunctions", "assess_maneuver_end_to_end"):
            self.reason = "CPU propagation and refinement"
        elif self.mode == "auto":
            self.reason = "No verified GPU benefit for this workload"

    def interrupted(self):
        return (self.cancel is not None and self.cancel.is_set()) or time.perf_counter() >= self.deadline

    def is_set(self):
        # Event-compatible boundary checks for the existing CPU broad phase.
        return self.interrupted()

    def mask(self, kind, a, b, first, second, threshold=0.):
        if isinstance(second, Reach):
            count = len(a) * second.dt.size
        elif kind == "chord":
            count = len(a) * first.size
        else:
            count = len(a) if kind == "shell" else second.size
        self.elements += count
        if self.interrupted():
            raise Interrupted()
        if self.disabled or self.mode == "cpu" or not count:
            return None
        if self.mode == "auto" and (not self.qualified or accelerator.info["cuda"] != "verified"):
            return None
        if self.mode in ("hybrid", "auto") and count < config.COMPUTE_MIN_ELEMENTS:
            if self.engine == "cpu":
                self.reason = "Below hybrid transfer threshold"
            return None
        try:
            if getattr(self, "heavy", False) and not getattr(self, "_checked_idle", False):
                self._checked_idle = True
                from app.services.ollama_runtime import reclaim
                reclaim(512 + config.COMPUTE_GPU_MIB)
                if self.interrupted():
                    raise Interrupted()
            result = accelerator.execute(self, kind, a, b, first, second, threshold)
            self.engine = "cpu+cuda"
            if kind not in self.stages:
                self.stages += (kind,)
            self.reason = None
            return result
        except Unavailable as exc:
            self.disabled = True
            self.reason = str(exc)
        except Interrupted:
            raise
        except Exception:
            self.disabled = True
            self.reason = "CUDA operation failed"
        if self.interrupted():
            raise Interrupted()
        free = metrics.memory()[1]
        floor = config.COLLISION_RAM_HEADROOM_MB if getattr(self, "heavy", False) else 512
        if free is not None and free < floor:
            raise self.overload("Not enough available RAM to safely replay CUDA work on CPU.")
        return None


def current():
    return getattr(_local, "job", None)


def mask(*args):
    job = current()
    return job.mask(*args) if job else None


def coordinated(kind, overload):
    """Never take a second slot during finalist screening or nested optimization."""
    def decorate(func):
        signature = inspect.signature(func) if kind == "collision" else None

        @functools.wraps(func)
        def run(*args, **kwargs):
            global _sequence, _last, _last_success, _waiting, _reserved
            if current() is not None:
                return func(*args, **kwargs)
            background = kwargs.pop("_sentinel", False)
            job = Job("sentinel" if background else kind, requested())
            job.overload = overload
            job.cancel = kwargs.get("cancel_event")
            if kind == "collision":
                reserve = int(config.COLLISION_MAX_TEMP_MEMORY_MB / config.COLLISION_MAX_CONCURRENT_SCREENINGS)
            else:
                reserve = int(config.MANEUVER_ENGINE_MEMORY_BUDGET_MB)
                if kind in ("assess_maneuver_end_to_end", "screen_finalist_secondary_conjunctions"):
                    reserve += int(config.SECONDARY_MAX_MEMORY_MB)
            if kind == "simulation":
                reserve = 16 + math.ceil(config.SIMULATION_MAX_SAMPLES_PER_SCENARIO * 8192 / metrics.MIB)
            job.heavy = False
            if signature:
                params = signature.bind(*args, **kwargs).arguments
                if "pairs" in params:
                    intervals = math.ceil(params["horizon_hours"] * 3600 / params["step_seconds"])
                    job.heavy = len(params["pairs"]) * intervals > LARGE_SCREEN
            with _gate:
                if not background:
                    _waiting += 1
                try:
                    until = time.monotonic() + config.COLLISION_QUEUE_TIMEOUT_SECONDS
                    while (_ai_active or _probing or len(_active) >= config.COMPUTE_JOBS or (background and _waiting)
                           or (job.heavy and _active) or any(j.heavy for j in _active.values())):
                        remaining = until - time.monotonic()
                        if background or remaining <= 0 or job.interrupted():
                            raise overload("Compute capacity busy. Retry later.")
                        _gate.wait(min(remaining, .2))
                    free = metrics.memory()[1]
                    available = None if free is None else free - _reserved
                    init = (job.mode in ("gpu", "hybrid") and accelerator.info["cuda"] != "verified"
                            and kind in ("collision", "screen_finalist_secondary_conjunctions",
                                         "assess_maneuver_end_to_end"))
                    if signature and "pairs" in params:
                        def plan(room):
                            return screen_memory(len(params["selected"]), len(params["pairs"]),
                                                 intervals + 1, room, reserve)

                        try:
                            fixed, workspace = plan(available)
                        except ValueError as exc:
                            raise overload(str(exc)) from exc
                        if init and available is not None:
                            try:
                                # Fit a smaller replayable tile alongside the CUDA context.
                                fixed, workspace = plan(available - 384)
                            except ValueError:
                                job.disabled = True
                                job.reason = "Insufficient host RAM for CUDA initialization"
                        job.workspace_mib = workspace
                        reserve = fixed + workspace
                    small_screen = (
                        signature is not None
                        and "pairs" in params
                        and not job.heavy
                        and len(params["pairs"]) <= SMALL_SCREEN_MAX_PAIRS
                    )
                    min_headroom = 256 if small_screen else 512
                    if available is not None and available < min_headroom + reserve:
                        raise overload("Insufficient available host RAM for calculation.")
                    if init and not job.disabled:
                        floor = config.COLLISION_RAM_HEADROOM_MB if job.heavy else 512
                        if available is None or available < floor + 384 + reserve:
                            job.disabled = True
                            job.reason = "Insufficient host RAM for CUDA initialization"
                        else:
                            reserve += 384
                    job.host_budget_mib = reserve
                    _sequence += 1
                    job.sequence = _sequence
                    _reserved += reserve
                    if _active:
                        job.contended = True
                        for active in _active.values():
                            active.contended = True
                    _active[job.sequence] = job
                finally:
                    if not background:
                        _waiting -= 1
            _local.job = job
            start = time.perf_counter()
            cpu_start = time.process_time()
            job.state = "running"
            result = None
            try:
                result = func(*args, **kwargs)
                if kind == "collision":
                    summary, events, complete = result
                    if complete and job.interrupted():
                        from app.models.collision import ScreeningCompleteness
                        summary = summary.model_copy(update={
                            "completeness": ScreeningCompleteness.PARTIAL,
                            "is_count_incomplete": True,
                            "warnings": [*summary.warnings, "Calculation cancelled or deadline reached."],
                        })
                        result = summary, events, False
                    job.state = summary.completeness.value
                else:
                    outcome = result[0] if kind == "simulate_maneuver" else result
                    status = getattr(outcome, "final_status", getattr(outcome, "status",
                                     getattr(outcome, "integration_status", "")))
                    code = str(getattr(status, "value", status) or "")
                    if code in ("failed", "reconstruction_unavailable"):
                        job.state = "failed"
                    elif ((kind == "simulate_maneuver" and code != "completed")
                          or "partial" in code or "incomplete" in code
                          or getattr(result, "completeness", "complete") != "complete"
                          or getattr(result, "optimization_status", "") == "partial_search"):
                        job.state = "partial"
                    else:
                        job.state = "complete"
                return result
            except BaseException:
                job.state = "failed"
                raise
            finally:
                _local.job = None
                job.process_cpu_ms = round((time.process_time() - cpu_start) * 1000, 3)
                job.duration_ms = round((time.perf_counter() - start) * 1000, 3)
                if job.cancel is not None and job.cancel.is_set():
                    job.state = "cancelled"
                elif time.perf_counter() >= job.deadline:
                    job.state = "timed_out"
                with _gate:
                    del _active[job.sequence]
                    _reserved -= reserve
                    if _last is None or _last.sequence < job.sequence:
                        _last = job
                    if job.state == "complete" and (_last_success is None or _last_success.sequence < job.sequence):
                        _last_success = job
                    _gate.notify_all()
                    record(job)
                if kind == "collision" and result is not None:
                    result[0].compute = asdict(job)
        return run
    return decorate


def status():
    mode = requested()
    device = accelerator.status()
    with _gate:
        active = [asdict(job) for job in _active.values()]
        last = asdict(_last) if _last else None
        success = _last_success.duration_ms if _last_success else None
        queued, ai, reserved = _waiting, _ai_active, _reserved
    effective = "cpu"
    if device["cuda"] == "verified" and device.get("free_vram_mib", 768) >= 768 and device.get("temperature_c", 0) < 85:
        effective = mode
    from app.services.ollama_runtime import diagnostics
    return dict(ollama=diagnostics(), mode=mode, effective=effective, queued=queued, ollama_active=ai,
                last_success_ms=success, reserved_mib=reserved,
                locked=config.COMPUTE_MODE != "auto", invalid=config.COMPUTE_INVALID,
                cores=config.COMPUTE_CORES, threads=config.COMPUTE_THREADS, jobs=config.COMPUTE_JOBS,
                workers=config.COLLISION_MAX_CONCURRENT_SCREENINGS, budget_mib=config.COMPUTE_GPU_MIB,
                min_elements=config.COMPUTE_MIN_ELEMENTS, active=active, last=last, **device, **metrics.cpu())
