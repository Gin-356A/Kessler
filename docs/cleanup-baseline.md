# Kessler Cleanup & Stabilisation — Baseline Record

- **Branch**: `cleanup/stabilise` (created from `main` at `a413502`)
- **Database backup (`backend/data/kessler_cache.db`, 524,288 bytes)**:
  - Before baseline checks SHA-256: `37B475CFE125773D474373EACDB14962777710A8C253A8DF8F929AA959BBE472`
  - After baseline `pytest` (mutated due to `_get_db_path()` env override bug): `8A79270A4489E2ABEC5A7F7E5C68DBA845AE4A944A76FCA8002106BEB4E0C74C`
  - Restored from backup and verified SHA-256: `37B475CFE125773D474373EACDB14962777710A8C253A8DF8F929AA959BBE472`

---

## 1. Local Workspace vs. Git `main` (`a413502`) Delta

Before creating any changes on `cleanup/stabilise`, the user's local workspace differed from `origin/main` (`a413502`) in these ways (preserved on `cleanup/stabilise`):

- **Modified tracked files (25)**:
  - `backend/app/services/collision_service.py`
  - `backend/tests/test_maneuver.py`
  - `frontend/index.html`, `frontend/package.json`, `frontend/package-lock.json`, `frontend/tsconfig.tsbuildinfo`
  - `frontend/src/App.tsx`, `frontend/src/index.css`, `frontend/src/main.tsx`
  - `frontend/src/api/client.ts`, `frontend/src/api/endpoints.ts`, `frontend/src/api/queries.ts`
  - `frontend/src/components/dashboard/{CatalogSidebar,ClockControlsBar,TelemetrySidebar}.tsx`
  - `frontend/src/components/globe/CesiumGlobe.tsx`, `frontend/src/components/layout/TopNavBar.tsx`, `frontend/src/components/ui/primitives.tsx`
  - `frontend/src/lib/coordinates.ts`, `frontend/src/state/missionControlContext.tsx`, `frontend/src/types/api.ts`
  - `frontend/src/test/{apiAndState.test.tsx,coordinates.test.ts,setup.ts}`
- **Deleted tracked file (1)**:
  - `frontend/src/components/dashboard/Step7BPlaceholderView.tsx`
- **New source & asset files (untracked in `main`)**:
  - `frontend/public/` (Earth textures, landing video & poster, plus 3 unreferenced images in `public/images/`)
  - `frontend/src/api/useOptionalTrajectory.ts`
  - `frontend/src/components/dashboard/{AnalyticsView,ConjunctionsView,FlightDirectorView,ManeuversView,OverviewShowcase,ReportsView}.tsx`
  - `frontend/src/components/globe/GlobeErrorBoundary.tsx`, `frontend/src/components/landing/LandingView.tsx`
  - `frontend/src/components/layout/{CommandPalette,Footer}.tsx`
  - `frontend/src/components/telemetry/OrbitalInstruments.tsx`
  - `frontend/src/components/ui/{PageOrbitalBackdrop,motion}.tsx`, `frontend/src/lib/airglow.ts`
  - `frontend/src/test/{airglowFeatures,redesignViews}.test.tsx`
- **Local non-repo / scratch directories (left untracked outside commits)**: `Skill/`, `Video/`

---

## 2. Frontend Baseline (`frontend/`)

- **Package counts (`package.json`)**: `16` dependencies, `13` devDependencies (`29` total)
- **Source file count (`frontend/src/`)**: `38` files (`.ts`, `.tsx`, `.css`, `vite-env.d.ts`)

| Check | Outcome | Timing | Notes |
| --- | --- | --- | --- |
| `npm ci` | Exit `0` | `17.98s` | Warning: `esbuild@0.28.2` postinstall script blocked by `allowScripts` |
| `npm run typecheck` | Exit `0` | `4.86s` | Zero TypeScript errors |
| `npm test` | Exit `0` (`4` files, `29` tests passed) | `12.10s` | `apiAndState`, `coordinates`, `airglowFeatures`, `redesignViews` |
| `npm run build` | Exit `0` (`4430` modules transformed) | `20.98s` | Vite chunk size warning (`> 500 kB`) on `index-DqrqcPH4.js` |

### Build Size (`dist/`: `388` files, `34,753,781` bytes / `33.14 MiB`)

Largest output artifacts / chunks:
1. `dist/media/all_trackable_1080p60.mp4`: `17,552.1 KB`
2. `dist/assets/index-DqrqcPH4.js`: `5,445.44 kB` (`gzip: 1,486.97 kB`)
3. `dist/earth/blue-marble.jpg`: `840.9 KB`
4. `dist/images/orbital-station-daylight.jpg`: `833.2 KB` (unreferenced)
5. `dist/images/orbital-constellation.jpg`: `751.5 KB` (unreferenced)
6. `dist/images/earth-terminator-horizon.jpg`: `642.3 KB` (unreferenced)
7. `dist/cesium/ThirdParty/basis_transcoder.wasm`: `489.1 KB`
8. `dist/cesium/Workers/chunk-FZYUOFLY.js`: `478.5 KB`
9. `dist/earth/black-marble.jpg`: `469.1 KB`
10. `dist/assets/index-BX6TKQ2P.css`: `79.97 kB` (`gzip: 15.61 kB`)

### Per-Route Headless Chromium Console & Network Errors/Warnings (Offline Demo)

Running Vite dev server (`127.0.0.1:5174`) against offline demo backend (`127.0.0.1:8000`) at `1920x1080` (SwiftShader software WebGL):

- **`landing` (`/`)**:
  - HTTP `404` + network error: `http://127.0.0.1:5174/ready` (`vite.config.ts` proxies `/api` and `/health` but omits `/ready`)
  - HTTP `404` + network error: `http://127.0.0.1:5174/favicon.ico`
  - 4 WebGL rendering warnings (SwiftShader software WebGL): `[.WebGL-...]GL Driver Message (OpenGL, Performance, GL_CLOSE_PATH_NV, High): GPU stall due to ReadPixels`
- **`orbital-picture` (`/?tab=earth-orbit&norad=25544`)**:
  - 2x HTTP `404` + network error: `http://127.0.0.1:5174/ready`
  - 3 WebGL rendering warnings (`GPU stall due to ReadPixels`) on first cold WebGL pass
- **`conjunctions` (`/?tab=conjunctions`)**:
  - HTTP `404` + network error: `http://127.0.0.1:5174/ready`
- **`maneuvers` (`/?tab=maneuvers`)**:
  - HTTP `404` + network error: `http://127.0.0.1:5174/ready`
- **`flight-director` (`/?tab=flight-director`)**:
  - HTTP `404` + network error: `http://127.0.0.1:5174/ready`
- **`analytics` (`/?tab=analytics`)**:
  - HTTP `404` + network error: `http://127.0.0.1:5174/ready`
- **`reports` (`/?tab=reports`)**:
  - HTTP `404` + network error: `http://127.0.0.1:5174/ready`

---

## 3. Backend Baseline (`backend/`)

- **`requirements.txt` entries**: `19` pinned packages
- **Source / test file counts**: `61` `.py` files under `backend/app/`, `16` `.py` files under `backend/tests/`, `2` `.py` files under `backend/benchmarks/`
- **`pip check`**: Exit `0` (`No broken requirements found.`)
- **`python -m compileall app -q`**: Exit `0`

### Offline Pytest Suite (`python -m pytest tests/ -v -m "not live"`)

- **Observed result**: **`215 passed, 3 failed, 4 deselected, 172 warnings`** in **`140.58s`** (wall `142.02s`; `222` items collected, `218` selected). *(Correction vs `README.md`: the codebase now contains 222 tests rather than 190.)*
- **3 Baseline Failures & Root Causes**:
  1. `tests/test_collisions.py::TestClosestApproachRefinement::test_high_relative_speed_and_seeded_analytical_encounters` — Failed assertion (`0.00681s > 0.005s`, `achieved_tolerance_seconds=0.037687s`). Root cause: `backend/.env` (matching `.env.example` line 44) sets `COLLISION_REFINE_TOLERANCE_SECONDS=0.05`, which `load_dotenv()` in `app/config.py:16` loads into `os.environ`, overriding `config.py:222` default `0.005`. **Held for user approval per Section 0 (tolerance / numeric threshold).**
  2. `tests/test_satellites.py::test_refresh_interval_and_cooldown_persist_across_restarts` — Failed because `satellite_service.py:130` `_get_db_path()` reads `os.environ.get("KESSLER_CACHE_DB_PATH") or KESSLER_CACHE_DB_PATH`, bypassing `patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", ...)` once `load_dotenv()` populates `KESSLER_CACHE_DB_PATH`. Also mutated `backend/data/kessler_cache.db`.
  3. `tests/test_satellites.py::test_corrupt_db_and_storage_failure_handled_gracefully` — Failed for the same `_get_db_path()` env-override isolation bug in `satellite_service.py:130`.

### Startup Modes & Logs (Isolated DB Copy)

| Mode | Startup to Ready | `/health` | `/ready` | Startup / Log Warnings or Errors |
| --- | --- | --- | --- | --- |
| **Offline demonstration** (`KESSLER_OFFLINE_MODE=1`, `KESSLER_DEMO_REFERENCE_TIME=2026-12-04T18:00:00Z`, `AI_ENABLED=0`) | `4.497s` | `200` | `200` (`594` records, `persisted`) | None — clean `INFO` logs only |
| **Skip preload** (`KESSLER_SKIP_PRELOAD=1`, `KESSLER_OFFLINE_MODE=1`, `AI_ENABLED=0`) | `3.896s` | `200` | `503` (`Offline mode active with empty satellite catalog.`) | Expected `503` readiness log; no errors or tracebacks |
| **Normal mode** (CelesTrak HEAD probe `200`, `KESSLER_OFFLINE_MODE=0`, `AI_ENABLED=0`) | `3.874s` | `200` | `200` (`594` records, `persisted`) | None — clean `INFO` logs only |

- **Knowledge Retrieval Cold Start**: Local disk contains `backend/knowledge_base/{sources.json, eval/evaluation_dataset.json, internal/kessler_technical_reference.md}` with no pre-built Chroma index or local embedding/reranker model directories. `/api/knowledge/status` returns `200` (`state: "unavailable"`, `ACTIVE_INDEX_NOT_FOUND`), and `POST /api/knowledge/retrieve` returns clean JSON `503 Service Unavailable` in `0.017s` cold (`0.002s` repeated).
