import argparse
import concurrent.futures
import ctypes
import ctypes.wintypes as wt
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple


def _log_progress(msg: str) -> None:
    print(msg, flush=True)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _safe_http_json(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    data = None
    headers: Dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            try:
                body = json.loads(raw)
            except json.JSONDecodeError as exc:
                return {
                    "ok": False,
                    "status": int(resp.status),
                    "body": None,
                    "elapsed_ms": elapsed_ms,
                    "error_type": "malformed_response",
                    "error": f"Invalid JSON response: {exc}",
                }
            if not isinstance(body, dict):
                return {
                    "ok": False,
                    "status": int(resp.status),
                    "body": None,
                    "elapsed_ms": elapsed_ms,
                    "error_type": "malformed_response",
                    "error": f"Expected JSON object, got {type(body).__name__}",
                }
            return {
                "ok": True,
                "status": int(resp.status),
                "body": body,
                "elapsed_ms": elapsed_ms,
                "error_type": None,
                "error": None,
            }
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
            body = parsed if isinstance(parsed, dict) else {"detail": parsed}
        except Exception:
            body = {"detail": raw}
        return {
            "ok": False,
            "status": int(exc.code),
            "body": body,
            "elapsed_ms": elapsed_ms,
            "error_type": "http_error",
            "error": f"HTTP {exc.code}: {body.get('detail', raw[:200])}",
        }
    except (TimeoutError, socket.timeout) as exc:
        return {
            "ok": False,
            "status": None,
            "body": None,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "error_type": "timeout",
            "error": f"Timed out after {timeout:.1f}s: {exc}",
        }
    except urllib.error.URLError as exc:
        err_type = "timeout" if isinstance(exc.reason, (TimeoutError, socket.timeout)) else "connection_error"
        return {
            "ok": False,
            "status": None,
            "body": None,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "error_type": err_type,
            "error": f"URL error: {exc.reason}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": None,
            "body": None,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


class _WinProcessMemoryCounters(ctypes.Structure):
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


def _sample_process_rss_mb(pid: Optional[int]) -> Tuple[Optional[float], str, Optional[str]]:
    if pid is None:
        return None, "unavailable", "External server URL provided; server PID unknown."
    try:
        import psutil

        proc = psutil.Process(pid)
        seen_pids: Set[int] = {proc.pid}
        total_bytes = int(proc.memory_info().rss)
        for child in proc.children(recursive=True):
            if child.pid not in seen_pids:
                seen_pids.add(child.pid)
                try:
                    total_bytes += int(child.memory_info().rss)
                except Exception:
                    pass
        return total_bytes / (1024.0 * 1024.0), "psutil_periodic_sampling", None
    except ImportError:
        pass
    except Exception as exc:
        return None, "psutil_periodic_sampling", f"psutil failed: {exc}"

    if sys.platform == "win32":
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = k32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return None, "windows_k32_get_process_memory_info_periodic_sampling", "OpenProcess returned null handle."
            try:
                pmc = _WinProcessMemoryCounters()
                pmc.cb = ctypes.sizeof(_WinProcessMemoryCounters)
                ok = k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
                if not ok:
                    return None, "windows_k32_get_process_memory_info_periodic_sampling", "K32GetProcessMemoryInfo failed."
                rss_mb = float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
                if rss_mb <= 0.0:
                    return None, "windows_k32_get_process_memory_info_periodic_sampling", "Non-positive WorkingSetSize."
                return rss_mb, "windows_k32_get_process_memory_info_periodic_sampling", None
            finally:
                k32.CloseHandle(handle)
        except Exception as exc:
            return None, "windows_k32_get_process_memory_info_periodic_sampling", str(exc)

    return None, "unavailable", "No supported RSS sampler available on this platform."


class _ServerRssMonitor:
    def __init__(self, pid: Optional[int], interval_s: float = 0.25) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.samples_mb: List[float] = []
        self.method: str = "unavailable"
        self.unavailable_reason: Optional[str] = None if pid is not None else "External server URL provided; server PID unknown."
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def sample_once(self) -> Optional[float]:
        val, method, reason = _sample_process_rss_mb(self.pid)
        with self._lock:
            if method != "unavailable":
                self.method = method
            if val is not None and val > 0.0:
                self.samples_mb.append(val)
                self.unavailable_reason = None
            elif not self.samples_mb and reason:
                self.unavailable_reason = reason
        return val

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self.pid is None:
            return
        self.sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            if self.samples_mb:
                return {
                    "memory_measurement_available": True,
                    "memory_measurement_method": self.method,
                    "memory_server_pid": self.pid,
                    "memory_sampling_interval_seconds": self.interval_s,
                    "memory_sample_count": len(self.samples_mb),
                    "peak_rss_mb": max(self.samples_mb),
                    "memory_unavailable_reason": None,
                }
            return {
                "memory_measurement_available": False,
                "memory_measurement_method": self.method,
                "memory_server_pid": self.pid,
                "memory_sampling_interval_seconds": self.interval_s,
                "memory_sample_count": 0,
                "peak_rss_mb": None,
                "memory_unavailable_reason": self.unavailable_reason or "No valid RSS samples collected.",
            }


def _verify_pid_owns_port(pid: Optional[int], port: Optional[int]) -> Optional[bool]:
    if pid is None or port is None:
        return None
    try:
        import psutil

        conns = psutil.Process(pid).net_connections(kind="inet")
        return any(c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN for c in conns)
    except Exception:
        return None


def _read_log_tail(log_path: Optional[str], max_chars: int = 4000) -> str:
    if not log_path or not os.path.isfile(log_path):
        return ""
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        return txt[-max_chars:] if len(txt) > max_chars else txt
    except Exception as exc:
        return f"<failed to read server log: {exc}>"


def _validate_physics_response(resp: Dict[str, Any], expected_norad: int = 25544) -> Tuple[bool, Optional[str]]:
    if not resp.get("ok") or resp.get("status") != 200:
        return False, f"HTTP {resp.get('status')} ({resp.get('error_type')}): {resp.get('error')}"
    body = resp.get("body")
    if not isinstance(body, dict):
        return False, "Physics response body is not a JSON object."
    if body.get("norad_cat_id") != expected_norad:
        return False, f"Unexpected norad_cat_id {body.get('norad_cat_id')!r} != {expected_norad}."
    pos = body.get("position")
    vel = body.get("velocity")
    geo = body.get("geographic")
    if not isinstance(pos, dict) or not all(k in pos for k in ("x_km", "y_km", "z_km")):
        return False, "Missing GCRS position coordinates in physics payload."
    if not isinstance(vel, dict) or "speed_km_s" not in vel:
        return False, "Missing velocity magnitude in physics payload."
    if not isinstance(geo, dict) or not all(k in geo for k in ("latitude_deg", "longitude_deg", "altitude_km")):
        return False, "Missing WGS84 geographic coordinates in physics payload."
    return True, None


def _write_export_safely(export_path: str, report: Dict[str, Any]) -> str:
    abs_path = os.path.abspath(export_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    target_path = abs_path
    if report.get("benchmark_status") != "complete" and os.path.isfile(abs_path):
        try:
            with open(abs_path, "r", encoding="utf-8") as ef:
                prev = json.load(ef)
            if isinstance(prev, dict) and prev.get("benchmark_status") == "complete":
                stem, ext = os.path.splitext(abs_path)
                target_path = f"{stem}.{report['benchmark_status']}{ext or '.json'}"
                print(
                    f"WARNING: Preserving existing complete report at {abs_path}; writing {report['benchmark_status']} report to {target_path}",
                    file=sys.stderr,
                )
        except Exception:
            pass
    tmp_dir = os.path.dirname(target_path)
    fd, tmp_path = tempfile.mkstemp(prefix="perf_report_", suffix=".tmp", dir=tmp_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tf:
            json.dump(report, tf, indent=2)
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    return target_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--export", default=None)
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    parser.add_argument("--cold-timeout", type=float, default=180.0)
    parser.add_argument("--warm-timeout", type=float, default=30.0)
    parser.add_argument("--concurrent-timeout", type=float, default=45.0)
    parser.add_argument("--expected-ranking-config-id", default="2052ab0094fbf38d")
    parser.add_argument("--expected-index-id", default="e52d7ec59a3c4dcf")
    args = parser.parse_args()

    if args.startup_timeout <= 0 or args.cold_timeout <= 0 or args.warm_timeout <= 0 or args.concurrent_timeout <= 0:
        raise ValueError("All timeout arguments must be positive.")

    proc: Optional[subprocess.Popen[bytes]] = None
    base_url = args.base_url
    server_pid: Optional[int] = None
    bound_port: Optional[int] = None
    log_file = None
    log_path: Optional[str] = None
    rss_monitor: Optional[_ServerRssMonitor] = None

    physics_endpoint = "/api/orbits/25544/position"
    completed_stages: List[str] = []
    errors: List[str] = []
    summary: Dict[str, Any] = {
        "benchmark_status": "failed",
        "expected_ranking_config_id": args.expected_ranking_config_id,
        "expected_index_id": args.expected_index_id,
        "physics_endpoint": physics_endpoint,
        "completed_stages": completed_stages,
        "errors": errors,
    }

    try:
        if base_url is None:
            bound_port = _find_free_port()
            base_url = f"http://127.0.0.1:{bound_port}"
            backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            fd, log_path = tempfile.mkstemp(prefix="kessler_phase5d_uvicorn_", suffix=".log")
            log_file = os.fdopen(fd, "wb")
            server_env = os.environ.copy()
            server_env.setdefault("KESSLER_OFFLINE_MODE", "1")
            _log_progress(f"[1/8] Starting uvicorn server on {base_url} (startup timeout={args.startup_timeout:.1f}s)...")
            proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(bound_port)],
                cwd=backend_dir,
                env=server_env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            server_pid = proc.pid
            rss_monitor = _ServerRssMonitor(server_pid, interval_s=0.25)
            rss_monitor.start()

            deadline = time.monotonic() + args.startup_timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log_file.flush()
                    raise RuntimeError(
                        f"Uvicorn exited prematurely with code {proc.returncode} on {base_url}.\nServer log:\n{_read_log_tail(log_path)}"
                    )
                probe = _safe_http_json(f"{base_url}/api/knowledge/status", timeout=2.0)
                if probe["ok"] and probe["status"] == 200:
                    if proc.poll() is not None:
                        log_file.flush()
                        raise RuntimeError(
                            f"Uvicorn exited right after readiness probe (code={proc.returncode}).\nServer log:\n{_read_log_tail(log_path)}"
                        )
                    owns_port = _verify_pid_owns_port(server_pid, bound_port)
                    if owns_port is False:
                        raise RuntimeError(
                            f"Port {bound_port} is responding but not owned by spawned uvicorn PID {server_pid}."
                        )
                    break
                time.sleep(0.25)
            else:
                log_file.flush()
                raise RuntimeError(
                    f"Timed out after {args.startup_timeout:.1f}s waiting for uvicorn readiness on {base_url}.\nServer log:\n{_read_log_tail(log_path)}"
                )
        else:
            _log_progress(f"[1/8] Using existing server at {base_url}...")
            rss_monitor = _ServerRssMonitor(None)
        completed_stages.append("server_ready")

        _log_progress("[2/8] Checking /api/knowledge/status and index identity...")
        st_resp = _safe_http_json(f"{base_url}/api/knowledge/status", timeout=args.warm_timeout)
        if not st_resp["ok"] or st_resp["status"] != 200:
            raise RuntimeError(f"Knowledge status failed: {st_resp['error_type']} {st_resp['error']}")
        st_body = st_resp["body"]
        assert st_body is not None
        if args.expected_index_id and st_body.get("index_id") != args.expected_index_id:
            raise RuntimeError(
                f"Index ID mismatch on /api/knowledge/status: got {st_body.get('index_id')!r}, expected {args.expected_index_id!r}."
            )
        summary["status_code"] = st_resp["status"]
        summary["status_ms"] = st_resp["elapsed_ms"]
        summary["initial_models_loaded"] = st_body.get("models_loaded")
        summary["index_id"] = st_body.get("index_id")
        completed_stages.append("knowledge_status")

        _log_progress(f"[3/8] Running cold retrieval (timeout={args.cold_timeout:.1f}s)...")
        cold_resp = _safe_http_json(
            f"{base_url}/api/knowledge/retrieve",
            method="POST",
            payload={"query": "Probability of collision threshold", "top_k": 5, "mode": "hybrid_reranked"},
            timeout=args.cold_timeout,
        )
        if not cold_resp["ok"] or cold_resp["status"] != 200:
            if log_file is not None:
                log_file.flush()
            raise RuntimeError(
                f"Cold retrieval failed ({cold_resp['error_type']}): {cold_resp['error']}\nServer log:\n{_read_log_tail(log_path)}"
            )
        cold_body = cold_resp["body"]
        assert cold_body is not None
        if args.expected_ranking_config_id and cold_body.get("ranking_config_id") != args.expected_ranking_config_id:
            raise RuntimeError(
                f"Frozen RankingConfigID mismatch: server used {cold_body.get('ranking_config_id')!r}, "
                f"expected {args.expected_ranking_config_id!r} (ensure KB_RERANKER_TOP_N=8, "
                f"KB_RERANKER_FUSION_WEIGHT=0.65, KB_RRF_FUSION_WEIGHT=0.35 are active in server environment)."
            )
        if args.expected_index_id and cold_body.get("index_id") != args.expected_index_id:
            raise RuntimeError(
                f"Index ID mismatch on cold retrieval: got {cold_body.get('index_id')!r}, expected {args.expected_index_id!r}."
            )
        summary["ranking_config_id"] = cold_body.get("ranking_config_id")
        summary["cold_retrieve_ms"] = cold_resp["elapsed_ms"]
        summary["cold_server_timings_ms"] = cold_body.get("timings_ms")
        completed_stages.append("cold_retrieval")

        warm_queries = [
            "Time of closest approach",
            "Kessler deterministic risk score",
            "Hypothetical maneuver limitations",
            "How is an impulsive maneuver expressed in the RTN frame?",
            "Why must a planned avoidance maneuver be screened for secondary conjunctions?",
        ]
        _log_progress(f"[4/8] Running {len(warm_queries)} warm uncached + cached retrieval pairs...")
        uncached_ms: List[float] = []
        cached_ms: List[float] = []

        for q in warm_queries:
            r1 = _safe_http_json(
                f"{base_url}/api/knowledge/retrieve",
                method="POST",
                payload={"query": q, "top_k": 5, "mode": "hybrid_reranked"},
                timeout=args.warm_timeout,
            )
            if not r1["ok"] or r1["status"] != 200:
                raise RuntimeError(f"Warm uncached query failed for {q!r}: {r1['error_type']} {r1['error']}")
            uncached_ms.append(float(r1["elapsed_ms"]))
            rss_monitor.sample_once()

            r2 = _safe_http_json(
                f"{base_url}/api/knowledge/retrieve",
                method="POST",
                payload={"query": q, "top_k": 5, "mode": "hybrid_reranked"},
                timeout=args.warm_timeout,
            )
            if not r2["ok"] or r2["status"] != 200 or not (r2["body"] or {}).get("served_from_cache"):
                raise RuntimeError(f"Warm cached query failed or missed cache for {q!r}: {r2['error_type']} {r2['error']}")
            cached_ms.append(float(r2["elapsed_ms"]))

        unc_sorted = sorted(uncached_ms)
        p95_idx = min(len(unc_sorted) - 1, max(0, int(0.95 * len(unc_sorted)) - 1))
        summary["warm_uncached_median_ms"] = statistics.median(uncached_ms)
        summary["warm_uncached_p95_ms"] = unc_sorted[p95_idx]
        summary["warm_cached_median_ms"] = statistics.median(cached_ms)
        completed_stages.append("warm_retrieval")

        _log_progress(f"[5/8] Measuring idle physics baseline on {physics_endpoint}...")
        idle_phys_resp = _safe_http_json(f"{base_url}{physics_endpoint}", timeout=10.0)
        idle_phys_ok, idle_phys_err = _validate_physics_response(idle_phys_resp)
        summary["physics_idle_status"] = idle_phys_resp.get("status")
        summary["physics_idle_ms"] = idle_phys_resp.get("elapsed_ms")
        summary["physics_idle_valid"] = idle_phys_ok
        if not idle_phys_ok:
            errors.append(f"Idle physics probe {physics_endpoint} failed: {idle_phys_err}")
        completed_stages.append("physics_idle")

        _log_progress(
            f"[6/8] Running 8-way concurrency burst (timeout={args.concurrent_timeout:.1f}s) + overlapping physics probe..."
        )
        burst_t0 = time.perf_counter()

        def _burst_call(idx: int) -> Dict[str, Any]:
            start_off_ms = (time.perf_counter() - burst_t0) * 1000.0
            res = _safe_http_json(
                f"{base_url}/api/knowledge/retrieve",
                method="POST",
                payload={
                    "query": f"What covariance realism requirements apply in conjunction screening case {idx}?",
                    "top_k": 3,
                    "mode": "hybrid_reranked",
                },
                timeout=args.concurrent_timeout,
            )
            end_off_ms = (time.perf_counter() - burst_t0) * 1000.0
            res["index"] = idx
            res["start_offset_ms"] = start_off_ms
            res["end_offset_ms"] = end_off_ms
            return res

        burst_results: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_burst_call, i) for i in range(8)]
            time.sleep(0.35)
            probe_start_ms = (time.perf_counter() - burst_t0) * 1000.0
            burst_phys_resp = _safe_http_json(f"{base_url}{physics_endpoint}", timeout=10.0)
            probe_end_ms = (time.perf_counter() - burst_t0) * 1000.0
            for f in futs:
                try:
                    burst_results.append(f.result())
                except Exception as exc:
                    burst_results.append(
                        {
                            "ok": False,
                            "status": None,
                            "body": None,
                            "elapsed_ms": 0.0,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "index": -1,
                            "start_offset_ms": 0.0,
                            "end_offset_ms": 0.0,
                        }
                    )

        burst_success_200 = [r for r in burst_results if r["ok"] and r["status"] == 200]
        burst_saturated_429 = [r for r in burst_results if r["status"] == 429]
        burst_failed = [
            {
                "index": r.get("index"),
                "status": r.get("status"),
                "error_type": r.get("error_type"),
                "error": r.get("error"),
                "elapsed_ms": r.get("elapsed_ms"),
            }
            for r in burst_results
            if not (r["ok"] and r["status"] == 200) and r["status"] != 429
        ]
        overlapping_200 = sum(
            1
            for r in burst_success_200
            if float(r.get("start_offset_ms", 0.0)) <= probe_end_ms
            and float(r.get("end_offset_ms", 0.0)) >= probe_start_ms
        )

        burst_phys_ok, burst_phys_err = _validate_physics_response(burst_phys_resp)
        summary["concurrency_burst_codes"] = [r.get("status") for r in burst_results]
        summary["concurrency_burst_success_count"] = len(burst_success_200)
        summary["concurrency_burst_saturated_429_count"] = len(burst_saturated_429)
        summary["concurrency_burst_failed_count"] = len(burst_failed)
        summary["concurrency_burst_failures"] = burst_failed
        summary["physics_during_burst_status"] = burst_phys_resp.get("status")
        summary["physics_during_burst_ms"] = burst_phys_resp.get("elapsed_ms")
        summary["physics_during_burst_valid"] = burst_phys_ok
        summary["physics_latency_diff_ms"] = (
            float(burst_phys_resp["elapsed_ms"]) - float(idle_phys_resp["elapsed_ms"])
            if burst_phys_resp.get("elapsed_ms") is not None and idle_phys_resp.get("elapsed_ms") is not None
            else None
        )
        summary["physics_probe_window_ms"] = [probe_start_ms, probe_end_ms]
        summary["overlapping_active_200_requests"] = overlapping_200
        if burst_failed:
            errors.append(f"{len(burst_failed)} concurrent request(s) failed: {burst_failed}")
        if not burst_success_200:
            errors.append("Zero concurrent retrieval requests succeeded with HTTP 200.")
        if not burst_phys_ok:
            errors.append(f"During-burst physics probe {physics_endpoint} failed: {burst_phys_err}")
        if overlapping_200 < 1:
            errors.append("Physics probe did not overlap any active HTTP 200 retrieval request.")
        completed_stages.append("concurrency_burst")

        _log_progress("[7/8] Running cached and uncached post-saturation recovery checks...")
        rec_cached_resp = _safe_http_json(
            f"{base_url}/api/knowledge/retrieve",
            method="POST",
            payload={"query": "Probability of collision threshold", "top_k": 5, "mode": "hybrid_reranked"},
            timeout=args.warm_timeout,
        )
        rec_cached_body = rec_cached_resp.get("body") or {}
        summary["post_burst_cached_recovery_code"] = rec_cached_resp.get("status")
        summary["post_burst_cached_recovery_ms"] = rec_cached_resp.get("elapsed_ms")
        summary["post_burst_cached_served_from_cache"] = rec_cached_body.get("served_from_cache")
        if not (rec_cached_resp["ok"] and rec_cached_resp["status"] == 200 and rec_cached_body.get("served_from_cache") is True):
            errors.append(
                f"Post-burst cached recovery failed: {rec_cached_resp.get('error_type')} {rec_cached_resp.get('error')} "
                f"(served_from_cache={rec_cached_body.get('served_from_cache')})"
            )

        rec_uncached_resp = _safe_http_json(
            f"{base_url}/api/knowledge/retrieve",
            method="POST",
            payload={
                "query": "What predictive duration does NASA NPR 8079.1 specify for Low-Earth Orbit screening?",
                "top_k": 5,
                "mode": "hybrid_reranked",
            },
            timeout=args.warm_timeout,
        )
        rec_uncached_body = rec_uncached_resp.get("body") or {}
        rec_unc_timings = rec_uncached_body.get("timings_ms") or {}
        summary["post_burst_uncached_recovery_code"] = rec_uncached_resp.get("status")
        summary["post_burst_uncached_recovery_ms"] = rec_uncached_resp.get("elapsed_ms")
        summary["post_burst_uncached_served_from_cache"] = rec_uncached_body.get("served_from_cache")
        summary["post_burst_uncached_ranking_config_id"] = rec_uncached_body.get("ranking_config_id")
        summary["post_burst_uncached_index_id"] = rec_uncached_body.get("index_id")
        summary["post_burst_uncached_server_total_ms"] = rec_unc_timings.get("total_ms")
        if not (
            rec_uncached_resp["ok"]
            and rec_uncached_resp["status"] == 200
            and rec_uncached_body.get("served_from_cache") is False
            and rec_uncached_body.get("ranking_config_id") == args.expected_ranking_config_id
            and rec_uncached_body.get("index_id") == args.expected_index_id
            and len(rec_uncached_body.get("evidence_items") or []) > 0
            and float(rec_unc_timings.get("total_ms") or 0.0) > 0.0
        ):
            errors.append(
                f"Post-burst uncached recovery failed validation: status={rec_uncached_resp.get('status')} "
                f"served_from_cache={rec_uncached_body.get('served_from_cache')} "
                f"ranking_config_id={rec_uncached_body.get('ranking_config_id')} "
                f"index_id={rec_uncached_body.get('index_id')} error={rec_uncached_resp.get('error')}"
            )
        completed_stages.append("post_burst_recovery")

        rss_monitor.stop()
        summary.update(rss_monitor.summary())

        if not errors:
            summary["benchmark_status"] = "complete"
        else:
            summary["benchmark_status"] = "partial"

        _log_progress("[8/8] Benchmark finished; emitting report...")
        print(json.dumps(summary, indent=2))
        if args.export:
            _write_export_safely(args.export, summary)
        return 0 if summary["benchmark_status"] == "complete" else 1
    except KeyboardInterrupt:
        if rss_monitor is not None:
            rss_monitor.stop()
            summary.update(rss_monitor.summary())
        errors.append("KeyboardInterrupt received.")
        summary["benchmark_status"] = "failed"
        print("Benchmark interrupted by user.", file=sys.stderr)
        if args.export:
            _write_export_safely(args.export, summary)
        return 130
    except Exception as exc:
        if rss_monitor is not None:
            rss_monitor.stop()
            summary.update(rss_monitor.summary())
        errors.append(f"{type(exc).__name__}: {exc}")
        summary["benchmark_status"] = "failed"
        if log_file is not None:
            log_file.flush()
        tail = _read_log_tail(log_path)
        print(f"Benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        if tail and "Server log:" not in str(exc):
            print(f"Server log:\n{tail}", file=sys.stderr)
        if args.export:
            _write_export_safely(args.export, summary)
        return 1
    finally:
        if rss_monitor is not None:
            rss_monitor.stop()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass
        if log_path and os.path.isfile(log_path):
            try:
                os.remove(log_path)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
