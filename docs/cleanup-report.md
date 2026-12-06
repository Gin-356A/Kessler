# Kessler Cleanup & Stabilisation Report

- **Branch**: `cleanup/stabilise` (branched from `main` at `a413502`; no merge or push performed)
- **Offline cache database integrity (`backend/data/kessler_cache.db`)**:
  - Backup SHA-256: `37B475CFE125773D474373EACDB14962777710A8C253A8DF8F929AA959BBE472`
  - Post-cleanup & final `pytest` SHA-256: `37B475CFE125773D474373EACDB14962777710A8C253A8DF8F929AA959BBE472` (byte-for-byte identical)

---

## 1. Baseline vs. Final Metrics

### Frontend (`frontend/`)

| Metric / Check | Baseline (`docs/cleanup-baseline.md`) | Final (`1b0a065` / `26c63ef`) | Delta / Notes |
| --- | --- | --- | --- |
| `package.json` deps | `16` runtime + `13` dev (`29` total) | `16` runtime + `13` dev (`29` total) | Unchanged pending removal approval |
| `frontend/src/` source files | `38` | `38` | `frontend/src/data/` empty dir and `tsconfig.tsbuildinfo` removed |
| `npm run typecheck` | Exit `0` (`4.86s`) | Exit `0` | Clean |
| `npm test` (`vitest run`) | Exit `0` (`4` files, `29` passed, `12.10s`) | Exit `0` (`4` files, `32` passed, `10.87s`) | `+3` regression tests (`26c63ef`) |
| `npm run build` | `4430` modules, `20.98s`, `388` files, `34,753,781` B (`33.14 MiB`) | `4430` modules, `17.29s`, `388` files, `34,761,096` B (`33.15 MiB`) | `+7.3 KB` (`+0.01 MiB`) from glass styles & bugfixes; bundle reductions await dep approval |
| Main JS / CSS chunk | `index-DqrqcPH4.js` `5,445.44 kB` (`gzip: 1,486.97 kB`) / `index-BX6TKQ2P.css` `79.97 kB` (`gzip: 15.61 kB`) | `index-FeK5LB70.js` `5,448.81 kB` (`gzip: 1,487.74 kB`) / `index-Iew2RNy4.css` `83.41 kB` (`gzip: 16.09 kB`) | `CESIUM_BASE_URL` & static assets preserved |
| Chromium dev routes (`offline`) | `/ready` `404` on all 7 routes, `/favicon.ico` `404` on landing, SwiftShader ReadPixels warnings | `0` console errors, `0` JS exceptions, `0` unexpected HTTP `4xx`/`5xx` across tested flows | `/ready`, `/docs`, `/openapi.json` proxied (`6b2a609`); expected `503` on unindexed `/api/knowledge/retrieve` handled inline |

### Backend (`backend/`)

| Metric / Check | Baseline (`docs/cleanup-baseline.md`) | Final (`1b0a065`) | Delta / Notes |
| --- | --- | --- | --- |
| `requirements.txt` entries | `19` pinned packages | `19` pinned packages | Unchanged pending removal/split approval |
| `pip check` | Exit `0` (`No broken requirements found.`) | Exit `0` (`No broken requirements found.`) | Clean |
| `python -m compileall app -q` | Exit `0` | Exit `0` | Clean |
| `python -m pytest tests/ -v -m "not live"` | `215 passed, 3 failed, 4 deselected, 172 warnings` (`140.58s`; `222` collected) | **`219 passed, 1 failed, 4 deselected, 172 warnings`** (`131.62s`; `224` collected) | Fixed `_get_db_path()` isolation + `decision_support` / `phase6d` DB leaks; `+2` regression tests (`459d1ee`, `bde3fbf`) |
| `kessler_cache.db` after `pytest` | Mutated during baseline (`8A79270A...`; restored) | Unchanged (`37B475CF...`) | Offline snapshot preserved byte-for-byte |

> [!WARNING]
> **Remaining test failure (held for explicit approval)**: `tests/test_collisions.py::TestIndependentNumericalValidation::test_high_relative_speed_and_seeded_analytical_encounters` (`assert 0.0068119228941867505 <= 0.005`). `backend/.env` and `backend/.env.example:44` set `COLLISION_REFINE_TOLERANCE_SECONDS=0.05`, overriding `app/config.py:222` default `0.005`. Because changing a numerical tolerance affects conjunction refinement precision, it was left untouched per Section 0.

---

## 2. Combined Removal & Dependency Audit (Grouped by Risk)

### Applied Now (Low-Risk Cleanups)

| Area | Item | Evidence / Action | Commit |
| --- | --- | --- | --- |
| Repo reports | `phase6_verify_report.json`, `phase6_targeted_verify.json`, `phase6d_eval_report.json`, `phase6d_perf_report.json`, `phase6d_targeted_eval.json` | Moved into [docs/reports/](file:///c:/AI%20project/Kessler/docs/reports) and updated refs in [README.md](file:///c:/AI%20project/Kessler/README.md) & [FRONTEND_INTEGRATION.md](file:///c:/AI%20project/Kessler/backend/FRONTEND_INTEGRATION.md) | `aad326d` |
| Repo clutter | 36 backend generated files (`scenario*`, `gen_*`, `instruct_*`, `phase6_diag/`, `phase6_diag_targeted/`) | Unreferenced by app/tests/scripts; deleted and added to `.gitignore` | `860f47a` |
| FE clutter | `frontend/.gitkeep`, tracked `frontend/tsconfig.tsbuildinfo`, empty `frontend/src/data/` | Removed & ignored `*.tsbuildinfo` in `.gitignore` | `e313c2e` |
| FE dead code | `MOTION_DURATION_FAST`, `MOTION_DURATION_PANEL`, `DropReveal`, `MaterializeBlock` (`motion.tsx`); `AIRGLOW` (`airglow.ts`); `export` on `toMetersFromKm` (`coordinates.ts`); `backendReferenceMode` (`missionControlContext.tsx`); 10 unused `:root` CSS vars (`index.css`) | Zero importers/readers via `knip` + grep; removed (unexported helper) | `03f3307` |
| BE dead helpers | `_estimate_integration_reservation_bytes` (`maneuver_service.py`), `_fetch_and_parse` (`satellite_service.py`) | Private helpers with zero call sites in `app/` or `tests/` | `4381095` |

### Pending User Approval (Medium / High Risk & Dependencies)

| Risk | Area | Candidate Item | Evidence Unused / Bundle Cost | Proposed Action |
| --- | --- | --- | --- | --- |
| **Medium** | FE pkg | `@fontsource/plus-jakarta-sans`, `@fontsource/space-grotesk` | Zero CSS/TS imports (`knip`); fonts bundled via `ibm-plex-mono` and `instrument-sans` | Remove from `frontend/package.json` |
| **Medium** | FE pkg | `three`, `@types/three` | Zero imports across `frontend/src` (`knip`) | Remove from `frontend/package.json` |
| **Medium** | FE assets | `frontend/public/images/{earth-terminator-horizon,orbital-constellation,orbital-station-daylight}.jpg` (`2.23 MB` total: `642.3 KB` + `751.5 KB` + `833.2 KB`) | Zero references in `src/`, `index.html`, or tests | Delete from `frontend/public/images/` (landing video & poster stay) |
| **Medium** | FE exports | `fetchSatelliteByNorad` (`endpoints.ts`), `kesslerQueryKeys` (`queries.ts`), `30` unused interfaces in `src/types/api.ts` | Exported symbols with zero external readers (`knip`) | Unexport or narrow to used API types |
| **Medium** | BE pkg | `fonttools==4.69.1` (`19.5 MB`), `pytest-asyncio==0.25.0` (0 `@pytest.mark.asyncio` tests), `pytest==8.3.4` in runtime `requirements.txt` | Zero runtime imports; `pytest` belongs in `requirements-dev.txt` | Remove `fonttools` & `pytest-asyncio`; move `pytest` to dev requirements |
| **Medium** | BE funcs | `maneuver_dynamics.has_dense_output`, `maneuver_service.evaluate_differential_at`, `optimization_service.get_reconstruction_stats`, `secondary_screening_service.get_secondary_resource_stats`, `session_context_service.format_bounded_history_snippet` | Zero callers in `app/` or `tests/` | Remove unreferenced non-private helpers |
| **Medium** | BE helpers | Duplicate helpers: `_sha256_file` (`x4`), `_dependency_versions` (`x2`), `_parse_retry_after` (`x2`), `_check_finite` (`x2`), `_golden_section_refine` (`x2` — orbital math) | Duplicated across services | Consolidate non-math helpers; confirm before unifying `_golden_section_refine` |
| **High** | FE heavy dep | `recharts` + transitive deps (`es-toolkit`, `decimal.js-light`, `d3-*`, `@reduxjs/toolkit`, `redux`, `immer`) — **`~1.34 MB` rendered / `~404 KB` gzip** (`recharts` alone `999 KB / 311.7 KB gzip`) | Used for scatter/bar/area charts in `ConjunctionsView`, `AnalyticsView`, `ManeuversView`, `TelemetrySidebar` | Keep or replace with lightweight custom SVG charts + resize observer (`~400 KB` gzip savings, medium-high UI test refactor) |
| **High** | FE heavy dep | `framer-motion` + `motion-dom` + `motion-utils` — **`461.5 KB` rendered / `154.5 KB` gzip** | Used for nav pill `layoutId` and popovers/collapsible transitions | Keep or replace with CSS WAAPI/transitions (`layoutId` FLIP rewrite required) |
| **High** | BE optional stack | Optional RAG stack (`torch 521 MB`, `transformers 114 MB`, `chromadb` stack `~349 MB`, `sentence-transformers`, `sklearn`, `sympy`, `networkx` — **`~1.05 GB` total**) | Verified app boots & all non-AI routes return `200 OK` without these packages (`bde3fbf` regression test) | Split into `requirements-optional-rag.txt` |
| **High** | Repo untracked | `Skill/`, `Video/` at repository root | User workspace directories outside git | Confirm whether to keep untracked/gitignored or archive outside repo |
| **High** | Config / math | `COLLISION_REFINE_TOLERANCE_SECONDS=0.05` in `.env` / `.env.example` vs `0.005` in `app/config.py:222` & `test_collisions.py:991` | Causes the single remaining `pytest` failure (`0.00681s > 0.005s`) | Approve aligning `.env`/`.env.example` to `0.005` (or updating test threshold) |

---

## 3. Active Navigation Glass & Footer Verification (Sections 3 & 4)

All navigation tabs (`Orbital Picture`, `Conjunctions`, `Maneuvers`, `Flight Director`, `More`, mobile drawer items), `Simulation clock mode` segmented bar, filter chips (`All`/`High/Critical`/`Moderate`/`Low`, category filters), and Flight Director inspector tabs (`Mission bindings`, `Handbook search`) use shared glass tokens in [index.css](file:///c:/AI%20project/Kessler/frontend/src/index.css) and [primitives.tsx](file:///c:/AI%20project/Kessler/frontend/src/components/ui/primitives.tsx):
- Fill `rgba(11, 18, 32, 0.08)` (`12%` hover), `1px solid rgba(11, 18, 32, 0.14)` border, top inset `rgba(255, 255, 255, 0.70)` + bottom inset `rgba(11, 18, 32, 0.06)`, shadow `0 4px 14px rgba(11, 18, 32, 0.10)`, radius `14px`, height `48px` (`min-h-12` controls / `min-h-14` nav).
- Motion: `400ms cubic-bezier(0.2, 0, 0, 1)` sliding pill, `0.98` active scale (`120ms`), `120ms` opacity cross-fade under `prefers-reduced-motion`, solid `#E6E9F0` fallback under `prefers-reduced-transparency` / missing `backdrop-filter`.
- Accessibility: `aria-current="page"`, high-contrast `bg-[#FEF7E6] text-[#7A5000]` conjunction count badge, `3px` `#0B1220` `:focus-visible` outline with `2px` `#FFFFFF` offset.
- Footer ([Footer.tsx](file:///c:/AI%20project/Kessler/frontend/src/components/layout/Footer.tsx)): Single-line (`Kessler 0.1.0` via `__APP_VERSION__` left; `Data: CelesTrak. Orbits: SGP4. For analysis only, not approved for spacecraft commands.` right), `14px` `#3B4558`, `53px` height on desktop, `8px` vertical stack on `360px`, hidden on Landing and Orbital Picture; `Sources` (`https://celestrak.org/`) and `API docs` (`/docs`) moved into the `More` menu & mobile drawer.

### Section 3 & 4 Screenshots (`C:\Users\plovd\.gemini\antigravity\brain\b1b1b927-9315-4a80-a6dd-88ea40f50f84\cleanup_screens\`)

- **Nav 1920px**: `nav-1920-default-active.png`, `nav-1920-hover.png`, `nav-1920-pressed.png`, `nav-1920-focused.png`, `nav-1920-active-hover.png`, `nav-1920-more-menu.png`
- **Nav 360px**: `nav-360-default-active.png`, `nav-360-hover.png`, `nav-360-pressed.png`, `nav-360-focused.png`, `nav-360-active-hover.png`
- **Footer 1920px**: `footer-1920-conjunctions.png`, `footer-1920-maneuvers.png`, `footer-1920-analytics.png`, `footer-1920-orbital-absent.png`
- **Footer 360px**: `footer-360-conjunctions.png`, `footer-360-maneuvers.png`, `footer-360-analytics.png`, `footer-360-orbital-absent.png`

---

## 4. Backend Endpoint, Startup, Shutdown & Concurrency Verification (Section 5)

### Lifecycle, Shutdown & Resource Checks (`offline_demo`, `skip_preload`, `normal_mode`)

- **Graceful shutdown (`CTRL_BREAK_EVENT`)**:
  - `offline_demo`: cleanly logged `Kessler shutting down.`, terminated in `0.15s` with zero tracebacks.
  - `skip_preload`: cleanly terminated in `0.15s` with shutdown hook logged.
- **Load & concurrency under active `72h` screening (`3.40s`)**:
  - `5x GET /health`: `38–68 ms` (`200 OK`)
  - `5x GET /api/satellites/summary`: `32–68 ms` (`200 OK`)
  - `5x GET /api/orbits/positions?limit=1000`: `1507–1558 ms` (`200 OK`)
  - `4` concurrent identical screening requests deduplicated cleanly (`724–726 ms`)
  - Health after abrupt mid-request socket drop: `200 OK`
  - Real `uvicorn` worker RSS delta across `25` full cycles (positions + collision summary + AI session create/delete): Working Set `169.45 -> 171.42 MB` (`+1.97 MB`), Private `1137.72 -> 1140.10 MB` (`+2.38 MB`) — bounded, zero leak.
- **Optional RAG cold/minimal startup (`bde3fbf`)**: Guarded `tokenizers`, `chromadb`, `pypdf`, and `bs4` imports behind lazy loaders; verified minimal non-AI server boot and `200 OK` across health, readiness, satellites, orbits, collisions, maneuvers, and AI/knowledge status endpoints even when all 8 optional ML/PDF/RAG libraries are blocked.

### Endpoint Test Matrix (`42/42` Verified Requests — Clean JSON, Zero Tracebacks/Secrets)

| Endpoint | Cases Checked | Status Codes | Latency Range |
| --- | --- | --- | --- |
| `GET /`, `/health`, `/ready` | Operational health & readiness | `200` (`503` on preload skip) | `1.7–16.1 ms` |
| `GET /api/satellites/*` | `/summary`, `?limit=50`, `/25544`, `/999999`, `/abc` | `200`, `404`, `422` | `11.8–22.2 ms` |
| `GET /api/orbits/*` | `/positions?limit=100`, `/25544/position`, `/999999/position`, `/25544/trajectory?72h`, `?73h` | `200`, `404`, `422` | `2.0–110.6 ms` |
| `GET /api/collisions/*` | `/summary`, `/screen` (`24h`, `72h`, `999h`), `/satellite/25544`, `/satellite/999999` | `200`, `404`, `422` | `1.6–2066.3 ms` |
| `POST /api/risk/assess` | Valid batch, empty/invalid payload | `200`, `422` | `3.5–22.5 ms` |
| `POST/GET/DELETE /api/maneuvers/*` | `/simulate` (`200`/`422`), `/optimize` (`200`), `/assess` (`200`), `/results/{id}` (`200`), `DELETE` (`200`), post-delete `GET` (`410`), missing (`404`) | `200`, `404`, `410`, `422` | `1.6–5287.5 ms` |
| `GET/POST /api/knowledge/*` | `/status` (`200`), empty query (`422`), valid query unindexed (`503`) | `200`, `422`, `503` | `1.8–13.9 ms` |
| `GET/POST/DELETE /api/ai/*` | `/status` (`200`), `POST /sessions` (`201`), `GET /sessions/{id}` (`200`), `/chat` (`200`/`422`), `/reset` (`200`), `DELETE` (`200`), post-delete `GET` (`404`), `>1 MB` body (`413`) | `200`, `201`, `404`, `413`, `422` | `0.9–20.5 ms` |

---

## 5. Full-Stack E2E Matrix (`1920px` & `360px` — Section 6)

Verified in headless Chromium with WebGL (`SwiftShader`) across **Offline demo (`1920` & `360`)**, **Normal (`1920`)**, and **Backend stopped (`1920`)**:

| Mode / Flow | Desktop `1920x1080` | Mobile `360x800` | Key Assertions & Screenshots |
| --- | --- | --- | --- |
| **Offline Demo — Landing & Orbital Picture** (`KESSLER_DEMO_REFERENCE_TIME=2026-12-06T15:00:00Z`) | Pass (`0` overflow) | Pass (`0` overflow) | Video + `Skip to app`; selected `ISS (ZARYA)` (`416.9 km`); `Playback` enabled; `View` menu & `Focus selected`; `Ctrl+K` palette; `More` links & `Offline snapshot` status; mobile stage filled 100% (`336x336` == `336x336`), clock controls single row (`310x58`). [`e2e-1920-orbital.png`, `e2e-360-orbital-fixed.png`] |
| **Offline Demo — Maneuvers** | Pass (`0` overflow) | Pass (`0` overflow) | Empty state `Quick-screen spacecraft pairs (50 km)` bound encounter automatically; toggled `Physics envelope`; ran `Run assessment` + `Simulate trajectory in 3D`; `DOP853 invariants valid`, `unverified_hypothetical`, `operationally_approved: false` intact. [`e2e-1920-maneuvers.png`] |
| **Offline Demo — Conjunctions** | Pass (`0` overflow) | Pass (`0` overflow) | `All pairs` screening (`100` events); batch risk assessment across all `100` events: `High / Critical: 3` + `Moderate: 6` + `Low: 91` = `100 === All (100)`; partial screening & `Pc unavailable` disclosures rendered cleanly. [`e2e-1920-conjunctions.png`, `e2e-360-conjunctions.png`] |
| **Offline Demo — Flight Director** | Pass (`0` overflow) | Pass (`0` overflow) | Deterministic prompt returned grounded server answer with `Physics-only mode (AI off)`; `Reset` enabled; `Handbook search` (`glass-active-pill`) showed clean inline notice `"Knowledge base index is not provisioned or built."` (`503`) with zero errors. [`e2e-1920-flight-director.png`] |
| **Offline Demo — Analytics & Reports** | Pass (`0` overflow) | Pass (`0` overflow) | Analytics `Starlink` filter & `Export CSV`; Reports dossier populated `594` tracked objects, `100` screened crossings, and `Maneuver study: Attached`. [`e2e-1920-analytics.png`, `e2e-1920-reports.png`] |
| **Normal mode (`KESSLER_OFFLINE_MODE=0`)** | Pass | — | `/ready` (`offline_mode: false`, `594` records), honest `Stale cache` status with live CelesTrak `403` rate/access warning surfaced cleanly; `0` JS errors. [`e2e-1920-normal-mode.png`] |
| **Backend stopped** | Pass | — | TopNavBar `More` shows `Offline`; Catalog shows `"Catalog unavailable. Check backend connection and reload."`; Conjunctions & Flight Director stay responsive without unhandled exceptions. [`e2e-1920-backend-down.png`] |

---

## 6. Bugs Fixed During This Pass (Commits `6b2a609` – `1b0a065`)

1. **Conjunction risk count mismatch (`ConjunctionsView.tsx`, commit `9bc7a9d` + regression test `26c63ef`)**: Only the first `25` events were risk-scored (`3 + 5 + 17 = 25 != 100`). Updated to chunk all screened events in batches of `100` matching `PublicRiskAssessRequest`.
2. **Maneuvers empty quick-screen horizon (`ManeuversView.tsx`, commit `9bc7a9d` + test `26c63ef`)**: `Quick-screen spacecraft pairs (50 km)` stayed at `24h` when zero active spacecraft encounters appeared; added automatic `72h` fallback sweep plus disabled button hints (`Run assessment`, `Simulate trajectory in 3D`).
3. **Mobile globe half-black void & wrapping clock bar (`CesiumGlobe.tsx`, `App.tsx`, `ClockControlsBar.tsx`, commit `9bc7a9d`)**: `CesiumGlobe` omitted `cn(...)` class forwarding and `ClockControlsBar` wrapped on `360px`. Switched mobile stage to `flex-none h-[42dvh] min-h-[300px]` (`336x336` = `100%` fill) and clock group to `grid-cols-3` (`310x58`).
4. **Disabled control hints & Flight Director glass tab (`FlightDirectorView.tsx`, `OverviewShowcase.tsx`, `AnalyticsView.tsx`, commit `9bc7a9d`)**: Switched `railTab` (`Mission bindings` / `Handbook search`) to `glass-control-item` / `glass-active-pill` and added explanatory `title` attributes across disabled buttons.
5. **Vite dev server `/ready` & `/docs` 404s + missing favicon (`frontend/vite.config.ts`, `frontend/index.html`, commit `6b2a609`)**: Added proxies for `/ready`, `/docs`, `/openapi.json` and inline SVG favicon.
6. **`_get_db_path()` test isolation precedence (`backend/app/services/satellite_service.py`, commit `459d1ee`)**: Preserved `patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", ...)` priority over initial `.env` values so tests never overwrite `backend/data/kessler_cache.db`.
7. **Backend test DB leakage (`backend/tests/test_decision_support.py` `78cc72e`, `backend/tests/test_phase6d_api_and_eval.py` `1b0a065`)**: Added `autouse` `tmp_path` DB and offline-mode isolation fixtures after finding cross-file cache leakage triggered live CelesTrak calls and mutated `kessler_cache.db`.
8. **Optional RAG dependency startup guards (`kb_{tokenizer,retrieval,indexing,extraction}_service.py`, `knowledge_base_service.py`, commit `bde3fbf`)**: Deferred `tokenizers`, `chromadb`, `pypdf`, and `bs4` top-level imports and added non-AI startup regression test.
9. **Environment template drift (`backend/.env.example`, commit `adb5669`)**: Documented all `config.py` / `session_context_service.py` env variables accurately.

---

## 7. Explicitly Unverified Items

- **Docker container build & healthcheck (`backend/Dockerfile`)**: Not run because Docker CLI is not installed in this environment (`DOCKER_NOT_INSTALLED`). Inspected statically (`python:3.11-slim`, non-root user, copies `app/` and `knowledge_base/`).
- **Live pytest suite (`pytest -m live`)**: Deselected (`4` tests) per default offline suite instructions; live connectivity during normal mode E2E hit CelesTrak `403` rate-limiting on `GROUP=starlink` (surfacing stale cache warnings cleanly).
- **Knowledge Base retrieval with populated Chroma index**: Pre-built Chroma vector store and local embedding/reranker directories are not provisioned on disk, so live E2E exercised the clean unindexed `503` path rather than indexed `200` retrieval (`test_knowledge_base_retrieval.py` exercises mocked/synthetic offline Chroma retrieval in pytest).
