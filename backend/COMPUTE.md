# Hybrid compute

## Installation and rollback

Use a virtual environment. The standard backend requirements remain CPU-only. From
the backend directory, install them with the existing CPU PyTorch wheel source.

```powershell
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

On a compatible CUDA 13 host, first check for an existing CuPy distribution.
Use only one distribution per interpreter. If absent, the optional second command
installs the CuPy wheel and toolkit libraries, without requesting a different PyTorch.

```powershell
python -m pip list | Select-String cupy
python -m pip install -r requirements-gpu.txt
```

The Windows verification used the existing .venv314 installation, Python 3.14.3,
CuPy 14.2.0, CPU PyTorch 2.15.0+cpu and driver 621.01. The driver reported 13050
and CuPy reported runtime 13020. These version numbers alone do not verify CUDA.
The probe runs both FP64 filters and checks their results. No CUDA-enabled
PyTorch, Ollama changes or system toolkit replacement is required. The separate
3.11.8 environment ran without CuPy. No installation was repeated.

To roll back, set `$env:KESSLER_COMPUTE_MODE='cpu'` in the backend launch
environment and restart the backend. This takes precedence over file settings and
prevents CUDA initialization. It preserves the catalog, reports, preferences,
watchlists and alerts. A restart releases any driver context from a previous GPU job.
Removing only the optional distribution is also supported.

## Controls

Open **Compute Engine** in the dashboard's selected object inspector. The panel
polls every 15 seconds only while expanded. Check CUDA explicitly or start an
eligible job. The probe and mode changes use POST /api/compute/probe and
/api/compute/mode. GET /api/compute/status never imports CuPy. Existing API
authentication and request limits still apply.

Protected deployments should set KESSLER_COMPUTE_ADMIN through a secret store and
use HTTPS. The dashboard sends this additional key in X-Kessler-Compute-Admin
only for control requests. It does not save the key. With no key, only direct
loopback dashboard requests on a server without demo authentication are accepted.
Do not expose an unauthenticated local development proxy to a network.
Behind a proxy, enforce the administrator key and preserve the existing trusted
proxy configuration.

Process environment takes precedence over dotenv. A non-auto server mode locks the
selector. With auto, the last atomic compute-mode.json preference beside the catalog
database wins, defaulting to auto. Invalid compute overrides select CPU. Changes
apply at admission. Resource limits are deployment settings in .env.example and
require restart. Use one backend process per GPU. Independent processes do not
share admission counters, cooldowns, profiles or allocator limits.

* CPU retains NumPy, spatial cKDTree pruning and the original refinement path.
* GPU prefers CUDA even for small supported filters. Hybrid requires at least
  KESSLER_GPU_MIN_ELEMENTS per filter. The 65,536 starting cutoff excludes the
  measured small and 62,500-pair workloads. It is a transfer guard, not proof of a win.
* Auto starts on CPU. Only complete, uncontended, matching real orbital workloads
  qualify. The in-process history keeps up to three timings per engine for 32
  workload keys. It requires at least two timings per engine, identical candidate
  and event signatures, and every measured CUDA run faster than every CPU run.
  It also requires a verified device and the hybrid cutoff. Input keys include
  catalog identity, UTC window, selection, algorithm and CPU configuration.
  Cache hits do not train the policy. No duplicate jobs are launched to train it.
  Changing the catalog or window can leave Auto on CPU indefinitely. The offline
  benchmark does not install policy overrides.
* CUDA evaluates the radial shell rejection on the optimized spatial path and
  endpoint squared distances on the bounded pair path. All final decisions on
  uncertain or nonfinite distances go through NumPy. Double precision, disabled
  contraction and a 16-epsilon guard cover rounding in the three-term dot product.
  Existing spatial padding, invalid-state tracking, units, frames and ordered
  candidate refinement remain intact. Skyfield/SGP4, DOP853 propagation, adaptive
  maneuver selection, secondary screening and risk classification stay on CPU.
  The small sequential optimizer workload offers no demonstrated GPU advantage.

## Resources and diagnostics

KESSLER_COMPUTE_JOBS defaults to one or two heavy jobs according to logical CPU
availability. Collision workers retain their own lower ceiling. Sentinel yields
when shared capacity is busy. Nested assessment stages reuse the same slot.
KESSLER_COMPUTE_THREADS sets native library thread environment variables before
service imports. These limits do not cap host CPU percentage, Python worker threads
or already-loaded third-party pools. Start the backend in a fresh interpreter.

A single nonblocking GPU permit protects a dedicated CuPy pool. Its default cap is
1,024 MiB. The engine reserves 512 MiB of device headroom, checks free VRAM and
available RAM, shrinks chunks under pressure and declines GPU work at 85 C when
temperature is available. These are application safeguards, not guarantees about
other applications, system memory or driver allocations. Temporary pool blocks are
released after each filter. Driver and compiled kernel state can remain until exit.
The in-memory CuPy compiler cache avoids writes to a user-profile cache.

CUDA errors discard the uncommitted filter mask. CPU replay uses the original
inputs and remaining deadline. Cancellation is cooperative between batches and
cannot interrupt a running kernel. Failures trigger 5 seconds of cooldown, then
60 seconds on repeated failures. Use Check CUDA after cooldown. Cached scientific
results remain reusable and carry their original computation metadata. No device
arrays are persisted. A partial, failed or cancelled run cannot establish safety.

Host CPU and backend CPU are interval samples normalized over host logical CPUs.
RAM and NVML counters are host/device-wide. GPU utilization for the backend alone
is unavailable. Pool counters are private to Kessler and exclude CUDA context and
other processes. Missing counters are unavailable, including the first CPU sample.

## Offline verification

```powershell
$env:KESSLER_TEST_CUDA='1'
.venv314/Scripts/python.exe -m pytest -q tests/test_compute.py
.venv314/Scripts/python.exe -m benchmarks.hybrid --maneuver
```

The benchmark uses deterministic synthetic OMM records, a 15-minute interval,
60-second samples and 5 km threshold. It times the screening core including
propagation, transfers, synchronization and refinement, excluding catalog creation,
HTTP and storage. Catalog caches are cleared before each cold-catalog measurement.
Only the first GPU calculation includes CUDA initialization. CPU time includes
monitoring overhead. The Windows working-set high-water counter covers the process
lifetime. The 50 ms host/device sampler can miss short peaks. Compare candidate
lists, identities, UTC TCA, miss distances and risk classes before interpreting
timing. Use --cpu-only for CPU environments.
