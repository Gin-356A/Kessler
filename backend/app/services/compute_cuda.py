"""Optional FP64 filters. Output is staged on host before publishing any mask."""
import importlib.util
import os
import threading
import time

import numpy as np

from app import config
from app.services import compute_metrics as metrics
from app.services.compute_metrics import MIB

# No contractions. Match NumPy's (x*x + y*y) + z*z and strict shell comparisons.
_SOURCE = r"""
extern "C" __global__ void shell(const int* a, const int* b, const double* lo,
    const double* hi, double threshold, int n, unsigned char* result) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) result[i] = lo[b[i]] > hi[a[i]] + threshold || lo[a[i]] > hi[b[i]] + threshold;
}
extern "C" __global__ void distance(const int* a, const int* b, const double* xyz,
    const double* reach2, int steps, int n, unsigned char* result) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int row = i / steps, t = i % steps;
    int p = 3 * (a[row] * (steps + 1) + t);
    int q = 3 * (b[row] * (steps + 1) + t);
    double x = xyz[q]-xyz[p], y = xyz[q+1]-xyz[p+1], z = xyz[q+2]-xyz[p+2];
    double u = xyz[q+3]-xyz[p+3], v = xyz[q+4]-xyz[p+4], w = xyz[q+5]-xyz[p+5];
    double d0 = (x*x + y*y) + z*z, d1 = (u*u + v*v) + w*w;
    double r = reach2[i];
    // Route nonfinite and rounding-sensitive comparisons back to the CPU.
    double d = fmin(d0,d1);
    result[i] = (!isfinite(d0) || !isfinite(d1) || !isfinite(r) ||
        fabs(d-r) <= 16.0 * 2.220446049250313e-16 * fmax(1.0, fmax(d,r))) ? 2 : (d < r);
}
"""


class Unavailable(Exception):
    pass


class Interrupted(Exception):
    pass


def reference(kind, a, b, first, second, threshold, indices):
    if kind == "shell":
        x, y = a[indices], b[indices]
        return (first[y] > second[x] + threshold) | (first[x] > second[y] + threshold)
    row, t = np.divmod(indices, second.shape[1])
    r0 = first[b[row], t] - first[a[row], t]
    r1 = first[b[row], t + 1] - first[a[row], t + 1]
    return np.minimum(np.sum(r0*r0, axis=1), np.sum(r1*r1, axis=1)) <= second[row, t]


class Accelerator:
    def __init__(self):
        self.lock = threading.Lock()
        self.module = self.cp = self.pool = self.bus = None
        self.failures = self.retry = 0
        try:
            installed = importlib.util.find_spec("cupy") is not None
        except (ValueError, ImportError, OSError):
            installed = False
        self.info = {"cuda": "unprobed", "cupy": installed}

    def status(self):
        return {**self.info, **metrics.device(self.bus),
                "cooldown_s": max(0, int(self.retry - time.monotonic()))}

    def _initialize(self):
        if not self.info["cupy"]:
            raise Unavailable("CuPy unavailable")
        os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
        import cupy as cp
        rt = cp.cuda.runtime
        count = rt.getDeviceCount()
        if count < 1:
            raise Unavailable("No CUDA device")
        props = rt.getDeviceProperties(0)
        self.bus = cp.cuda.Device(0).pci_bus_id
        self.info.update(devices=count, name=props["name"].decode(errors="replace"),
                         runtime=rt.runtimeGetVersion(), driver=rt.driverGetVersion(),
                         cupy_version=cp.__version__, total_vram_mib=props["totalGlobalMem"] // MIB)
        self.cp = cp
        self.pool = cp.cuda.MemoryPool()
        self.pool.set_limit(size=config.COMPUTE_GPU_MIB * MIB)
        self.module = cp.RawModule(code=_SOURCE, options=("--fmad=false",))
        a, b = np.array([0, 1], "i"), np.array([1, 2], "i")
        radii = np.array([10., 11., 13.])
        pos = np.zeros((3, 3, 3))
        pos[:, :, 0] = radii[:, None]
        for kind, x, y, expected in [
            ("shell", radii, radii, [False, True]),
            ("distance", pos, np.array([[1., .99], [4.1, 3.9]]), [True, False, True, False]),
        ]:
            if not np.array_equal(self._batch(kind, a, b, x, y, 1., None).ravel(), expected):
                raise Unavailable("CUDA parity check failed")
        self.info.update(cuda="verified", error=None)

    def _budget(self):
        device = metrics.device(self.bus or 0)
        if device.get("temperature_c", 0) >= 85:
            raise Unavailable("GPU temperature guard")
        free = device.get("free_vram_mib")
        if free is not None and free < 768:
            raise Unavailable("Insufficient free VRAM")
        if self.cp is not None:
            free = self.cp.cuda.runtime.memGetInfo()[0] // MIB
        # Leave device headroom and half the remaining space for overhead/other users.
        return min(config.COMPUTE_GPU_MIB, max(0, (free - 512) // 2) if free is not None
                   else config.COMPUTE_GPU_MIB) * MIB

    def _batch(self, kind, a, b, first, second, threshold, job):
        cp = self.cp
        size = len(a) if kind == "shell" else second.size
        with cp.cuda.using_allocator(self.pool.malloc):
            kernel = self.module.get_function(kind)
            start = time.perf_counter()
            arrays = tuple(cp.asarray(np.ascontiguousarray(x)) for x in (a, b, first, second))
            cp.cuda.get_current_stream().synchronize()
            upload = time.perf_counter() - start
            output = cp.empty(size, dtype=cp.uint8)
            self.info.update(pool_used=self.pool.used_bytes(), pool_reserved=self.pool.total_bytes())
            param = np.float64(threshold) if kind == "shell" else np.int32(second.shape[1])
            kernel(((size + 255) // 256,), (256,), (*arrays, param, np.int32(size), output))
            cp.cuda.get_current_stream().synchronize()
            start = time.perf_counter()
            mask = output.get()
            if job:
                job.transfer_ms += 1000 * (upload + time.perf_counter() - start)
                job.peak_pool_mib = max(job.peak_pool_mib, self.pool.total_bytes() / MIB)
                job.gpu_batches += 1
        if mask.size != size or np.any(mask > (1 if kind == "shell" else 2)):
            raise Unavailable("Invalid CUDA mask")
        uncertain = np.flatnonzero(mask == 2)
        for i in range(0, len(uncertain), 8192):
            if job and job.interrupted():
                raise Interrupted()
            idx = uncertain[i:i+8192]
            mask[idx] = reference(kind, a, b, first, second, threshold, idx)
        sample = np.linspace(0, size-1, min(size, 16), dtype=int)
        if not np.array_equal(mask[sample], reference(kind, a, b, first, second, threshold, sample)):
            raise Unavailable("CUDA mask validation failed")
        return mask.astype(bool).reshape((len(a),) if kind == "shell" else second.shape)

    def _run(self, job, kind, a, b, first, second, threshold):
        if job and job.interrupted():
            raise Interrupted()
        if self.info["cuda"] != "verified":
            free = metrics.memory()[1]
            if free is not None and free < 896:
                raise Unavailable("Insufficient RAM for CUDA initialization")
            self._budget()
            self._initialize()
        if job is None:
            return None
        if kind not in ("distance", "shell"):
            raise Unavailable("Unsupported CUDA operation")
        if (a.ndim != 1 or a.shape != b.shape or a.dtype.kind not in "iu" or b.dtype.kind not in "iu"
                or not len(a) or min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= len(first)
                or (kind == "shell" and (first.ndim != 1 or second.shape != first.shape))
                or (kind == "distance" and (second.ndim != 2 or second.shape[0] != len(a)
                    or second.shape[1] < 1 or first.shape != (len(first), second.shape[1]+1, 3)))):
            raise Unavailable("Invalid CUDA filter shape")
        if first.dtype != np.float64 or second.dtype != np.float64:
            raise Unavailable("Unsupported input precision")
        cols = 1 if kind == "shell" else second.shape[1]
        result = np.empty((len(a),) if kind == "shell" else second.shape, dtype=bool)
        start = 0
        while start < len(a):
            if job.interrupted():
                raise Interrupted()
            budget = self._budget()
            available = budget // 2 - first.nbytes - (second.nbytes if kind == "shell" else 0)
            rows = min(131072, 524288 // cols, available // (16 + 12 * cols))
            ram = metrics.memory()[1]
            if ram is not None and ram < 1024:
                rows //= 4
            if rows < 1:
                raise Unavailable("GPU allocation budget too small")
            stop = min(len(a), start + rows)
            y = second if kind == "shell" else second[start:stop]
            result[start:stop] = self._batch(kind, a[start:stop].astype("i", copy=False),
                b[start:stop].astype("i", copy=False), first, y, threshold, job)
            start = stop
        if job.interrupted():
            raise Interrupted()
        return result

    def execute(self, job=None, kind=None, a=None, b=None, first=None, second=None, threshold=0.):
        if not self.lock.acquire(False):
            raise Unavailable("GPU busy")
        try:
            if time.monotonic() < self.retry:
                raise Unavailable(self.info.get("error") or "GPU cooling down")
            try:
                result = self._run(job, kind, a, b, first, second, threshold)
                self.failures = 0
                return result
            except Interrupted:
                raise
            except Exception as exc:
                self.failures += 1
                reason = str(exc) if isinstance(exc, Unavailable) else "CUDA " + type(exc).__name__
                self.info.update(cuda="unavailable", error=reason)
                self.retry = time.monotonic() + (60 if self.failures >= 2 else 5)
            # Leave the except block before freeing pool blocks referenced in tracebacks.
            raise Unavailable(reason)
        finally:
            try:
                if self.pool is not None:
                    self.pool.free_all_blocks()
                    self.info.update(pool_used=self.pool.used_bytes(), pool_reserved=self.pool.total_bytes())
            except Exception:
                self.info.update(cuda="unavailable", error="CUDA cleanup failed")
                self.retry = time.monotonic() + 60
            finally:
                self.lock.release()


accelerator = Accelerator()
