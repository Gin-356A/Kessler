# Phase 2 CPU measurements

## Scope and verification

Windows, 12 logical CPUs, two configured compute threads, Python 3.14.3,
Skyfield 1.49, NumPy 2.4.6 and compiled sgp4 2.27. The offline catalog is
deterministic with a forced crossing. Timings include screen_collisions with
its normal limits, evidence, refinement and response construction. They exclude
catalog I/O, HTTP, alert delivery and signature verification after the call.
Sentinel uses the real single-target screening path with a five-minute shift.
Fresh clears the result cache. Cold means first call in a new interpreter after
imports. Warm fresh still calculates the entire screen with orbital models resident.

Values are milliseconds, before → after. N counts timed samples per version.
Repeated rows use medians. The 168-hour and jitter rows compare the runtime
reference switches with optimized execution. Other rows use the original
pre-change engine. The switches retain the small object-indexing improvements.

| Workload | N | Process CPU | Reduction | Elapsed |
|---|---:|---:|---:|---:|
| Fresh 500 × 1 h cold | 1 | 250 → 109 | 56.3% | 258 → 105 |
| Fresh 500 × 1 h warm | 3 | 234 → 78 | 66.7% | 231 → 80 |
| Fresh 2,000 × 1 h cold | 1 | 2,125 → 406 | 80.9% | 2,147 → 415 |
| Fresh 2,000 × 1 h warm | 3 | 2,047 → 375 | 81.7% | 2,055 → 368 |
| Fresh 500 × 24 h cold | 1 | 1,984 → 1,391 | 29.9% | 1,959 → 1,387 |
| Fresh 500 × 24 h warm | 1 | 1,875 → 1,344 | 28.3% | 1,890 → 1,332 |
| Fresh 500 × 72 h cold | 1 | 5,609 → 4,063 | 27.6% | 5,542 → 4,099 |
| Fresh 2,000 × 24 h cold | 1 | 12,484 → 5,516 | 55.8% | 12,555 → 5,598 |
| Result hit 500 × 1 h | 3 × 100 | 0.469 → 0.469 | 0% | 0.391 → 0.392 |
| Sentinel 500 × 24 h first | 1 | 1,313 → 844 | 35.7% | 1,263 → 827 |
| Sentinel 500 × 24 h rolling | 3 | 1,203 → 547 | 54.5% | 1,207 → 536 |
| Sentinel 500 × 24 h rolling with 123,456 µs drift per scan | 3 | 1,063 → 688 | 35.3% | 1,225 → 809 |
| Sentinel 100 × 72 h rolling | 2 | 2,258 → 1,281 | 43.3% | 2,230 → 1,283 |
| Sentinel 40 × 168 h rolling | 1 | 5,078 → 2,844 | 44.0% | 4,997 → 2,931 |
| Forced CUDA broad phase 2,000 × 1 h warm | 2 | 5,172 → 844 | 83.7% | 2,289 → 374 |
| Maneuver 6 h | 3 | 1,844 → 1,828 | 0.8% | 1,853 → 1,848 |
| Maneuver 9 h | 3 | 2,188 → 2,156 | 1.4% | 2,189 → 2,169 |

Windows process CPU increments were about 15.6 ms. The repeated 2,000-object
one-hour CPU ranges were 2,031–2,063 vs 344–422 ms. Rolling 24-hour aligned
scans took 1,172–1,250 vs 547 ms. Single runs establish observed costs only.
Cached and maneuver improvements are inconclusive. Maneuver runs used the
synthetic catalog propagator and real DOP853 search with three candidates.
Both versions found no suitable candidate and agreed on the recorded burn,
delta-v, candidate status and closest approach. Integration consumed 2.56 of
3.52 profiled CPU seconds. Solver and tolerances are unchanged.

## Changes and limits

Two instrumented 2,000-object one-hour runs had cumulative core CPU of
3.641 → 0.969 s, propagation 1.312 → 0.438 s, broad phase 0.734 → 0.422 s
and refinement 0.312 → 0.094 s. Profiling adds overhead. Deduplication alone
previously used 0.750 s building pair mappings. Collision screening now builds
ordered compact pairs for disjoint catalogs, bounds dense lookup to 16 MiB
and a fraction of the per-job budget, and indexes objects during refinement
and deduplication. Only 13 intervals reached refinement out of a million pairs.
Consecutive refinement requests can share the exact Skyfield time grid.
Orbit propagation batches SatrecArray calls and shares the FP64 frame rotation.
Unsupported or failed batches use per-object Skyfield diagnostics.

Sentinel caches valid coarse states in per-process LRU blocks by orbital data,
object, timescale, backend setting and exact UTC minute grid including fractions.
Screening and refinement run again. The last aligned scan reused 718,500 of
721,000 slots including window seams. With jitter only 500 seam slots matched.
Live wall-clock scheduling can exhibit jitter. No timestamps are rounded.
Jobs report reused_states, coarse_states and process_cpu_ms. Process time
includes concurrent work. Reused scans cannot train Auto mode.

Peak process working set for 2,000 objects fell from 355 to 162 MiB over
one hour and 371 to 233 MiB over 24 hours. Four aligned Sentinel calls rose
from 189 to 238 MiB peak, jittered from 190 to 265 MiB. Block eviction was
tested with a 1 MiB budget. These short runs do not establish long-term
stability. Cache storage is estimated separately from scratch space and
allocator overhead. Low available RAM below 1 GiB clears the cache on access.

One, two and four threads gave similar 500-object timings within noise.
Keep the existing adaptive default. Forced CUDA used more CPU than optimized
CPU-only screening. The last GPU run measured 4.77 ms transfer time and
1.16 MiB peak tracked pool, excluding CUDA context and other VRAM. No new
transfers or GPU SGP4 implementation. No live contention or extended soak test.

## Acceptance

- **Scientific checks passed for measured cases.** Same 60 s sampling, 5 km
  threshold and full eligible pair counts. Candidate indices and event hashes
  matched including IDs, UTC TCA, separation, relative velocity and risk.
  The first 168 h benchmark hit the response cap. A rerun checked all 1,948
  retained events before pagination. No partial runs counted. Direct tests
  compared positions, velocities, validity and warnings including deep-space,
  eccentric and invalid inputs. The installed SGP4 Julian-date verification passed.
- **Implementation checks passed.** Python 3.14.3 with real CUDA passed 165
  targeted tests, one deselected. Python 3.11.8 CPU-only passed 106, two
  deselected. Live tests were excluded and real CUDA was excluded on CPU-only.
  No failures, skips or external blockers in these selections.
- **Performance target met selectively.** Large fresh screens and aligned
  rolling scans met or exceeded 40%. Smaller long screens, first scans and
  jittered scans fell short. No demonstrated benefit for cached hits or
  maneuvers. No extrapolation to 2,000 objects at 72 hours or live catalogs.

## Reproduction and controls

Run from backend in the existing environment. Each invocation uses a new
process. Add --profile separately for attribution, --gpu for the existing CUDA
path or --reference to disable optional fast paths for comparison.

```text
python -m benchmarks.phase2 2000 1 -r 4
python -m benchmarks.phase2 2000 24 -r 1
python -m benchmarks.phase2 500 1 --cached -r 4
python -m benchmarks.phase2 500 24 --sentinel -r 4
python -m benchmarks.phase2 500 24 --sentinel --jitter-us 123456 -r 4
python -m benchmarks.phase2 40 168 --sentinel -r 2
python -m benchmarks.phase2_maneuver
```

Startup settings in app/config.py and .env.example are KESSLER_FAST_SCREENING
and KESSLER_FAST_SGP4 (both default 1, set 0 to disable), plus
KESSLER_SENTINEL_STATE_CACHE_MIB (default 64, range 0–256, zero disables).
Restarting discards all trajectory blocks. Service changes are in
collision_service.py, orbit_service.py, sentinel_states.py and compute_engine.py.
Regression coverage is in tests/test_phase2.py.
