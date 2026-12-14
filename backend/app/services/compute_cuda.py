"""Optional FP64 filters. Output is staged on host before publishing any mask."""
from dataclasses import dataclass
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
extern "C" __global__ void reach(const int* a, const int* b, const double* xyz,
    const double* speed, const double* radius, const double* dt, double threshold,
    double earth, double mu, double perturb, int steps, int n, unsigned char* result) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int row = i / steps, t = i % steps;
    int x = a[row]*(steps+1)+t, y = b[row]*(steps+1)+t;
    double ra = radius[a[row]*steps+t], rb = radius[b[row]*steps+t];
    // Outside the orbital domain retain the interval for CPU evaluation.
    if (!(ra >= earth && rb >= earth)) { result[i]=1; return; }
    double r=fmin(ra,rb), v0=speed[x]+speed[y], v1=speed[x+1]+speed[y+1];
    double accel=1.25*(2.*mu/(r*r))+perturb;
    double bound=threshold+0.5*fmax(v0,v1)*dt[t]+0.125*accel*(dt[t]*dt[t]);
    double limit=bound*bound;
    int p=3*x, q=3*y;
    double u=xyz[q]-xyz[p], v=xyz[q+1]-xyz[p+1], w=xyz[q+2]-xyz[p+2];
    double d0=(u*u+v*v)+w*w;
    u=xyz[q+3]-xyz[p+3]; v=xyz[q+4]-xyz[p+4]; w=xyz[q+5]-xyz[p+5];
    double d1=(u*u+v*v)+w*w, d=fmin(d0,d1);
    result[i]=(!isfinite(d0)||!isfinite(d1)||!isfinite(v0)||!isfinite(v1)||!isfinite(limit)||
        fabs(d-limit)<=1.e-12*fmax(1.,fmax(d,limit))) ? 2 : (d<limit);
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
extern "C" __global__ void chord(const double* xyz, const double* primary,
    const double* pad, int steps, int n, unsigned char* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int t = i % steps, q = 3*t, p = 3*(i + i/steps);
    double x=xyz[p]-primary[q], y=xyz[p+1]-primary[q+1], z=xyz[p+2]-primary[q+2];
    double u=xyz[p+3]-primary[q+3]-x, v=xyz[p+4]-primary[q+4]-y, w=xyz[p+5]-primary[q+5]-z;
    double den=(u*u+v*v)+w*w;
    double s=den>1.e-24 ? fmin(1.,fmax(0.,-((x*u+y*v)+z*w)/den)) : 0.;
    x+=s*u; y+=s*v; z+=s*w;
    double d=sqrt((x*x+y*y)+z*z);
    result[i]=(!isfinite(den) || !isfinite(d) || !isfinite(pad[t]) ||
               fabs(d-pad[t])<=1.e-10*fmax(1.,d)) ? 2 : (d<pad[t]);
}
"""


class Unavailable(Exception):
    pass


class Interrupted(Exception):
    pass


@dataclass(frozen=True)
class Reach:
    speed: np.ndarray
    radius: np.ndarray
    dt: np.ndarray
    earth: float
    mu: float
    perturb: float

    def compare(self, a, b, t, dist2, threshold):
        r = np.minimum(self.radius[a,t], self.radius[b,t])
        speed = np.maximum(self.speed[a,t] + self.speed[b,t],
                           self.speed[a,t+1] + self.speed[b,t+1])
        accel = 1.25 * (2.0*self.mu / np.maximum(r, self.earth)**2) + self.perturb
        bound = threshold + .5*speed*self.dt[t] + .125*accel*(self.dt[t]**2)
        return ~(r >= self.earth) | (dist2 <= bound*bound)


def reference(kind, a, b, first, second, threshold, indices):
    if kind == "chord":
        rows, t = np.divmod(indices, first.size)
        d = a[rows, t] - b[t]
        v = (a[rows, t+1] - b[t+1]) - d
        den = np.sum(v*v, axis=1)
        s = np.where(den > 1e-24, np.clip(-np.sum(d*v, axis=1) / np.maximum(den, 1e-24), 0., 1.), 0.)
        closest = d + s[:, None]*v
        return np.sqrt(np.sum(closest*closest, axis=1)) <= first[t]
    if kind == "shell":
        x, y = a[indices], b[indices]
        return (first[y] > second[x] + threshold) | (first[x] > second[y] + threshold)
    row, t = np.divmod(indices, second.dt.size if isinstance(second, Reach) else second.shape[1])
    r0 = first[b[row], t] - first[a[row], t]
    r1 = first[b[row], t + 1] - first[a[row], t + 1]
    dist2 = np.minimum(np.sum(r0*r0, axis=1), np.sum(r1*r1, axis=1))
    if isinstance(second, Reach):
        return second.compare(a[row], b[row], t, dist2, threshold)
    return dist2 <= second[row, t]


class Accelerator:
    def __init__(self):
        self.lock = threading.Lock()
        self._resident = {}
        self.module = self.cp = self.pool = self.bus = None
        self.failures = self.retry = 0
        try:
            installed = importlib.util.find_spec("cupy") is not None
        except (ValueError, ImportError, OSError):
            installed = False
        self.info = {"cuda": "unprobed", "cupy": installed}

    def status(self):
        return {**self.info, **metrics.device(self.bus or 0),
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
            runtime_free = self.cp.cuda.runtime.memGetInfo()[0] // MIB
            free = min(free, runtime_free) if free is not None else runtime_free
            if free < 768:
                raise Unavailable("Insufficient free VRAM")
        # Leave device headroom and half the remaining space for overhead/other users.
        return min(config.COMPUTE_GPU_MIB, max(0, (free - 512) // 2) if free is not None
                   else config.COMPUTE_GPU_MIB) * MIB

    def _batch(self, kind, a, b, first, second, threshold, job):
        cp = self.cp
        fused = isinstance(second, Reach)
        cols = first.size if kind == "chord" else (1 if kind == "shell" else first.shape[1]-1)
        size = len(a) * cols
        with cp.cuda.using_allocator(self.pool.malloc):
            kernel = self.module.get_function("reach" if fused else kind)
            start = time.perf_counter()
            inputs = (a, b, first) if kind == "chord" else (a, b, first, second)
            if fused:
                inputs = (a, b, first, second.speed, second.radius, second.dt)
            # Synchronous copies from pageable buffers avoid retaining pinned host blocks.
            buffers = []
            for index, source in enumerate(inputs):
                # Only the pair indices change between subdivisions of a fused tile.
                # The execute lock owns these immutable inputs until the final subdivision.
                if fused and index >= 2 and index in self._resident:
                    buffers.append(self._resident[index])
                    continue
                device = cp.empty(source.shape, dtype=source.dtype)
                host = np.ascontiguousarray(source)
                cp.cuda.runtime.memcpy(device.data.ptr, host.ctypes.data, host.nbytes,
                                       cp.cuda.runtime.memcpyHostToDevice)
                if fused and index >= 2:
                    self._resident[index] = device
                buffers.append(device)
            arrays = tuple(buffers)
            cp.cuda.get_current_stream().synchronize()
            upload = time.perf_counter() - start
            output = cp.empty(size, dtype=cp.uint8)
            self.info.update(pool_used=self.pool.used_bytes(), pool_reserved=self.pool.total_bytes())
            param = np.float64(threshold) if kind == "shell" else np.int32(cols)
            if fused:
                arrays += tuple(map(np.float64, (threshold, second.earth, second.mu, second.perturb)))
            begin, end = cp.cuda.Event(), cp.cuda.Event()
            begin.record()
            kernel(((size + 255) // 256,), (256,), (*arrays, param, np.int32(size), output))
            end.record()
            end.synchronize()
            start = time.perf_counter()
            mask = output.get()
            if job:
                job.transfer_ms += 1000 * (upload + time.perf_counter() - start)
                job.peak_pool_mib = max(job.peak_pool_mib, self.pool.total_bytes() / MIB)
                job.gpu_batches += 1
                job.kernel_ms += cp.cuda.get_elapsed_time(begin, end)
                job.peak_batch = max(job.peak_batch, size)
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
        return mask.view(np.bool_).reshape((len(a),) if kind == "shell" else (len(a), cols))

    def _run(self, job, kind, a, b, first, second, threshold):
        if job and job.interrupted():
            raise Interrupted()
        if self.info["cuda"] != "verified":
            free = metrics.memory()[1]
            if free is None or free < 896:
                raise Unavailable("Insufficient RAM for CUDA initialization")
            self._budget()
            self._initialize()
        if job is None:
            return None
        if kind == "chord":
            cols = first.size
            if (not cols or a.ndim != 3 or a.shape[1:] != (cols+1, 3) or b.shape != a.shape[1:]
                    or any(x.dtype != np.float64 for x in (a, b, first))):
                raise Unavailable("Invalid chord input")
        else:
            fused = isinstance(second, Reach)
            if fused:
                cols = second.dt.size
                if (kind != "distance" or not cols or first.shape != (len(first), cols+1, 3)
                        or second.speed.shape != first.shape[:2] or second.radius.shape != (len(first), cols)
                        or second.dt.shape != (cols,) or any(x.dtype != np.float64 for x in
                            (second.speed, second.radius, second.dt))):
                    raise Unavailable("Invalid reach input")
            if kind not in ("distance", "shell"):
                raise Unavailable("Unsupported CUDA operation")
            if (a.ndim != 1 or a.shape != b.shape or a.dtype.kind not in "iu" or b.dtype.kind not in "iu"
                    or not len(a) or min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= len(first)
                    or (kind == "shell" and (first.ndim != 1 or second.shape != first.shape))
                    or (kind == "distance" and not fused and (second.ndim != 2 or second.shape[0] != len(a)
                        or second.shape[1] < 1 or first.shape != (len(first), second.shape[1]+1, 3)))):
                raise Unavailable("Invalid CUDA filter shape")
            if first.dtype != np.float64 or (not fused and second.dtype != np.float64):
                raise Unavailable("Unsupported input precision")
            cols = 1 if kind == "shell" else first.shape[1]-1
        result = np.empty((len(a),) if kind == "shell" else (len(a), cols), dtype=bool)
        row_limit = 131072
        start = 0
        while start < len(a):
            if job.interrupted():
                raise Interrupted()
            budget = self._budget()
            available = budget // 2 - first.nbytes - (second.nbytes if kind == "shell" else 0)
            if isinstance(second, Reach):
                available -= second.speed.nbytes + second.radius.nbytes + second.dt.nbytes
            if kind == "chord":
                available -= b.nbytes
            rows = min(row_limit, 524288 // cols, available // (32 + (32 if kind == "chord" else 12) * cols))
            ram = metrics.memory()[1]
            if ram is not None and ram < 512:
                raise Unavailable("Host memory pressure")
            if ram is not None and ram < 1024:
                rows = max(1, rows // 4) if rows > 0 else 0
            if rows < 1:
                raise Unavailable("GPU allocation budget too small")
            stop = min(len(a), start + rows)
            try:
                if kind == "chord":
                    result[start:stop] = self._batch(kind, a[start:stop], b, first, None, threshold, job)
                else:
                    y = second if kind == "shell" or fused else second[start:stop]
                    result[start:stop] = self._batch(kind, a[start:stop].astype("i", copy=False),
                        b[start:stop].astype("i", copy=False), first, y, threshold, job)
            except Exception as exc:
                if (self.cp is None or not isinstance(exc, self.cp.cuda.memory.OutOfMemoryError)
                        or job.retries >= 2 or stop-start <= 1):
                    raise
                row_limit = (stop-start)//2
                job.retries += 1
            else:
                start = stop
                continue
            self._resident.clear()
            self.pool.free_all_blocks()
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
                self._resident.clear()
                if self.pool is not None:
                    self.pool.free_all_blocks()
                    self.info.update(pool_used=self.pool.used_bytes(), pool_reserved=self.pool.total_bytes())
            except Exception:
                self.info.update(cuda="unavailable", error="CUDA cleanup failed")
                self.retry = time.monotonic() + 60
            finally:
                self.lock.release()


accelerator = Accelerator()
