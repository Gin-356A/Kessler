import argparse
import asyncio
import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set

from app.main import app
from app.models.grounded_ai import GroundedContextSelection, GroundedGenerationRequest, GroundedScenario
from app.services import grounded_ai_service, kb_retrieval_service, llm_service, orbit_service, satellite_service, session_context_service


class _WinMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _win_rss_mb(pid: int) -> Optional[float]:
    if sys.platform != "win32":
        return None
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        k32.OpenProcess.restype = wt.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_WinMemoryCounters), wt.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wt.BOOL
        k32.CloseHandle.argtypes = [wt.HANDLE]
        k32.CloseHandle.restype = wt.BOOL

        h = k32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return None
        try:
            pmc = _WinMemoryCounters()
            pmc.cb = ctypes.sizeof(_WinMemoryCounters)
            if not k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return None
            val = float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
            return val if val > 0.0 else None
        finally:
            k32.CloseHandle(h)
    except Exception:
        return None


def _find_ollama_rss_mb() -> Optional[float]:
    if sys.platform != "win32":
        return None
    seen_pids: Set[int] = set()
    total = 0.0
    found = False
    for img in ("ollama.exe", "ollama_llama_server.exe"):
        try:
            out = subprocess.check_output(
                ["tasklist", "/FI", f"IMAGENAME eq {img}", "/FO", "CSV", "/NH"],
                text=True,
                timeout=5,
            )
            for line in out.splitlines():
                parts = [p.strip('"') for p in line.split('","')]
                if len(parts) >= 2 and parts[1].isdigit():
                    pid = int(parts[1])
                    if pid in seen_pids:
                        continue
                    seen_pids.add(pid)
                    val = _win_rss_mb(pid)
                    if val is not None:
                        total += val
                        found = True
        except Exception:
            continue
    return total if found else None


def _query_nvidia_smi_mb() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        vals = [float(ln.strip()) for ln in out.splitlines() if ln.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


class _CombinedMemorySampler:
    def __init__(self, backend_pid: int, interval_s: float = 0.25) -> None:
        self.backend_pid = backend_pid
        self.interval_s = interval_s
        self.backend_samples: List[float] = []
        self.ollama_samples: List[float] = []
        self.gpu_samples: List[float] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def sample_once(self) -> None:
        b = _win_rss_mb(self.backend_pid)
        o = _find_ollama_rss_mb()
        g = _query_nvidia_smi_mb()
        with self._lock:
            if b is not None:
                self.backend_samples.append(b)
            if o is not None:
                self.ollama_samples.append(o)
            if g is not None:
                self.gpu_samples.append(g)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "sampling_interval_seconds": self.interval_s,
                "backend_rss_sample_count": len(self.backend_samples),
                "peak_backend_rss_mb": max(self.backend_samples) if self.backend_samples else None,
                "ollama_rss_sample_count": len(self.ollama_samples),
                "peak_ollama_rss_mb": max(self.ollama_samples) if self.ollama_samples else None,
                "gpu_vram_sample_count": len(self.gpu_samples),
                "peak_gpu_vram_used_mb": max(self.gpu_samples) if self.gpu_samples else None,
                "memory_note": "Process working sets (Windows WorkingSetSize) and GPU VRAM are reported separately without summing shared pages.",
            }


async def _run_benchmark(export_path: Optional[str]) -> int:
    satellite_service.load_persisted_cache()
    llm_service.initialize_llm_service()
    sampler = _CombinedMemorySampler(os.getpid(), interval_s=0.25)
    sampler.start()
    try:
        idle_t0 = time.monotonic()
        idle_pos = await asyncio.to_thread(orbit_service.calculate_single_position, 25544)
        idle_phys_ms = (time.monotonic() - idle_t0) * 1000.0

        req = GroundedGenerationRequest(
            user_query="Explain the orbital state of ISS NORAD 25544 and how NASA CARA defines conjunction risk.",
            context_selection=GroundedContextSelection(
                scenario=GroundedScenario.SATELLITE_EXPLANATION,
                norad_id=25544,
                include_rag_evidence=True,
            ),
        )
        t0 = time.monotonic()

        async def _overlapping_probe() -> tuple[int, float]:
            await asyncio.sleep(0.35)
            p0 = time.monotonic()
            pos_resp = await asyncio.to_thread(orbit_service.calculate_single_position, 25544)
            return pos_resp.norad_cat_id, (time.monotonic() - p0) * 1000.0

        import httpx

        session_context_service.initialize_session_store()
        resp, (probe_norad, overlap_phys_ms) = await asyncio.gather(
            grounded_ai_service.generate_grounded(req),
            _overlapping_probe(),
        )
        wall_ms = (time.monotonic() - t0) * 1000.0

        api_chat_ms = None
        api_chat_status = None
        concurrent_statuses: List[int] = []
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://kessler.local") as api_client:
            s_r = await api_client.post("/api/ai/sessions")
            sid = s_r.json().get("session_id") if s_r.status_code == 201 else None
            c_t0 = time.monotonic()
            c_r = await api_client.post(
                "/api/ai/chat",
                json={
                    "user_query": "What does Time of Closest Approach mean?",
                    "session_id": sid,
                },
            )
            api_chat_ms = (time.monotonic() - c_t0) * 1000.0
            api_chat_status = c_r.status_code

            conc_resps = await asyncio.gather(
                *[
                    api_client.post(
                        "/api/ai/chat",
                        json={"user_query": f"Explain conjunctions briefly ({i})."},
                    )
                    for i in range(4)
                ]
            )
            concurrent_statuses = [r.status_code for r in conc_resps]

        sampler.stop()

        report: Dict[str, Any] = {
            "execution_status": resp.execution_status.value,
            "validation_status": resp.validation.status.value,
            "wall_clock_ms": wall_ms,
            "stage_timings_ms": resp.stage_timings_ms,
            "idle_lightweight_physics_ms": idle_phys_ms,
            "idle_lightweight_physics_norad_id": idle_pos.norad_cat_id,
            "overlapping_lightweight_physics_ms": overlap_phys_ms,
            "overlapping_lightweight_physics_norad_id": probe_norad,
            "api_chat_ms": api_chat_ms,
            "api_chat_status": api_chat_status,
            "concurrent_api_statuses": concurrent_statuses,
            "session_stats": session_context_service.get_session_stats(),
            "memory": sampler.summary(),
            "usage": resp.usage.model_dump(mode="json") if resp.usage else None,
            "budget": resp.budget.model_dump(mode="json"),
            "warnings": list(resp.warnings),
        }
        print(json.dumps(report, indent=2))
        if export_path:
            os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
            with open(export_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        return 0
    finally:
        sampler.stop()
        session_context_service.shutdown_session_store()
        await llm_service.shutdown_llm_service()
        kb_retrieval_service.shutdown_retrieval_service()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", default=None)
    args = parser.parse_args()
    return asyncio.run(_run_benchmark(args.export))


if __name__ == "__main__":
    raise SystemExit(main())
