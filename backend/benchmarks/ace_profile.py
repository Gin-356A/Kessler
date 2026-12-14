"""Offline matched stage timings. Run one mode per fresh interpreter on Windows."""
import argparse
import ctypes as ct
import hashlib
import json
import threading
import time
from contextlib import ExitStack
from unittest.mock import patch

from benchmarks.hybrid import (START, DataSourceStatus, ScreeningMode, catalog, compute_metrics,
                               cs, engine, risk_service)


def process_memory():
    # PROCESS_MEMORY_COUNTERS_EX (64-bit Windows).
    buf = (ct.c_size_t * 10)()
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), buf, ct.sizeof(buf)):
        raise ct.WinError()
    return [round(buf[i]/1048576, 2) for i in (2, 9, 1)]


def run(mode, n, hours):
    compute_metrics.device(0)
    records = catalog(n)
    pairs = [(i,j) for i in range(n//2) for j in range(n//2,n)]
    stages = {}
    samples = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            samples.append((*process_memory(), compute_metrics.memory()[1],
                            compute_metrics.device(0).get("used_vram_mib", 0)))
            stop.wait(.025)

    def timed(fn, name):
        def call(*args, **kwargs):
            start = time.perf_counter()
            index = len(samples)
            result = fn(*args, **kwargs)
            stats = stages.setdefault(name, [0, 0, 0])
            stats[0] += round((time.perf_counter()-start)*1000, 2)
            for row in samples[index:] + [process_memory()]:
                stats[1] = max(stats[1], row[0])
                stats[2] = max(stats[2], row[1])
            return result
        return call

    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "requested", return_value=mode))
        for name in ("_propagate_window", "_broad_phase_screen_window", "_refine_candidate_intervals"):
            stack.enter_context(patch.object(cs, name, timed(getattr(cs, name), name)))
        gpu = engine.accelerator
        stack.enter_context(patch.object(gpu, "_initialize", timed(gpu._initialize, "init")))
        worker = threading.Thread(target=sample, daemon=True)
        worker.start()
        try:
            for i in range(2):
                stages.clear()
                offset = len(samples)
                start = time.perf_counter()
                s, events, complete = cs._run_screening_core(
                    ScreeningMode.SATELLITES_VS_DEBRIS, START, START, "explicit", hours, 60, 5.,
                    None, None, records, pairs, n, 0, [],
                    {r.category: DataSourceStatus.PERSISTED for r in records},
                    DataSourceStatus.PERSISTED, False, True, cs.compute_dataset_id(records))
                elapsed = round((time.perf_counter()-start)*1000, 2)
                rows = samples[offset:] + [(*process_memory(), compute_metrics.memory()[1], compute_metrics.device(0).get("used_vram_mib", 0))]
                signature = [(e.dataset_id, e.event_id, e.tca_utc, e.minimum_separation_km,
                              e.relative_velocity_gcrs_km_s,
                              risk_service.assess_conjunction(e, s.completeness, START).risk_classification)
                             for e in events]
                print(json.dumps(dict(mode=mode, run=i, n=n, hours=hours, ms=elapsed, stages=stages,
                    peaks=[max(col) if k != 3 else min(col) for k,col in enumerate(zip(*rows))],
                    events=len(events), digest=hashlib.sha256(repr(signature).encode()).hexdigest(),
                    compute={k:s.compute[k] for k in ("engine","kernel_ms","transfer_ms","stages","reason")})), flush=True)
                assert complete and s.fully_screened_pairs == len(pairs) and not s.unexamined_intervals
                assert len(events) == s.total_events_detected and not s.is_count_incomplete
                if mode == "gpu":
                    assert s.compute["engine"] == "cpu+cuda"
        finally:
            stop.set()
            worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cpu", "gpu"))
    parser.add_argument("n", type=int, default=300, nargs="?")
    parser.add_argument("hours", type=float, default=2, nargs="?")
    args = parser.parse_args()
    run(args.mode, args.n, args.hours)
