# Kessler Backend — Independent Deployment & Integration Guide

The Kessler backend is a standalone FastAPI + Skyfield + SciPy + RAG + AI Flight Director service. It operates independently of any frontend implementation and exposes complete OpenAPI schemas at `/openapi.json`, `/docs`, and `/redoc`.

## 1. Supported Deployment Modes

1. **Local Development (`AI_ENABLED=0` or `1`)**
   - Uses local `venv`, SQLite cache at `data/kessler_cache.db`, and optional local Ollama (`http://127.0.0.1:11434`, model `qwen3:4b-instruct`).
2. **Local Offline Demonstration**
   - Set `KESSLER_OFFLINE_MODE=1`, `KESSLER_DEMO_REFERENCE_TIME=2026-11-28T06:30:00Z`, and `KESSLER_CACHE_DB_PATH` pointing to an isolated copy of `data/kessler_cache_backup.db`.
3. **Independently Hosted Backend (AI Disabled)**
   - Set `AI_ENABLED=0`. All satellite catalog, SGP4 orbit/trajectory, collision screening, deterministic risk scoring, maneuver simulation/optimization/secondary screening, and deterministic Flight Director endpoints (`/api/ai/chat`) remain fully operational.
4. **Independently Hosted Backend (Compatible AI Provider)**
   - Local Ollama (`AI_PROVIDER=ollama`, `AI_MODEL_ID=qwen3:4b-instruct`, `AI_OLLAMA_KEEP_ALIVE=5m`) or remote OpenAI-compatible HTTPS endpoint (`AI_ALLOW_REMOTE_INFERENCE=1`, `AI_BASE_URL=https://...`, `AI_API_KEY=...`).

## 2. Persistent Storage & Provisioning

- **SQLite Catalog Cache (`/app/data/kessler_cache.db`):** Mount a persistent volume at `/app/data`. SQLite runs with `PRAGMA busy_timeout=5000`, `PRAGMA journal_mode=WAL`, and `BEGIN IMMEDIATE` atomic transactions. Back up by copying `kessler_cache.db` when idle or via SQLite online backup API.
- **Knowledge Base & Models:** `knowledge_base/` contains internal technical references and prebuilt Chroma/BM25 retrieval artifacts (when provisioned). Embedding (`BAAI/bge-small-en-v1.5`) and reranker models require local cache or download on first retrieval initialization.

## 3. Hardware Requirements (Estimated & Measured)

- **AI-Disabled Backend (Catalog + SGP4 + Screening + Maneuvers):** `>= 2 vCPU`, `>= 2 GB RAM` (maneuver/secondary screening buffers capped by `MANEUVER_ENGINE_MEMORY_BUDGET_MB=128`, `SECONDARY_MAX_MEMORY_MB=64`, `COLLISION_MAX_TEMP_MEMORY_MB=256`), `>= 1 GB` disk. Not suitable for ultra-low-memory (<512 MB) free-tier containers.
- **AI-Enabled Backend (`qwen3:4b-instruct` + RAG embeddings):** `>= 4–8 vCPU`, `>= 8–16 GB RAM` (and optional `>= 4 GB VRAM` GPU for Ollama acceleration), `>= 6 GB` disk.

## 4. Public API Contracts (Frontend-Independent)

- **Health & Readiness:** `GET /`, `GET /health` (`HealthResponse`), `GET /ready` (returns `200` when session store & catalog are ready, `503` otherwise).
- **Units & Coordinate Frames:** Cartesian state vectors (`x_km`, `y_km`, `z_km`, `vx_km_s`, `vy_km_s`, `vz_km_s`, `speed_km_s`) use **GCRS**; geographic points (`latitude_deg`, `longitude_deg`, `altitude_km`) use **WGS84**; maneuver impulses use **m/s** (`rtn` or `gcrs`). All timestamps are timezone-aware **UTC ISO-8601**.
- **Result Lifetimes:** Screening cache (`300s` TTL, `max 32`), secondary/maneuver public results (`1800s` TTL, `max 32`, returning `404` if unknown or `410` if expired/evicted).
- **Security:** Configure `KESSLER_CORS_ORIGINS` (comma-separated origins) and `KESSLER_MAX_REQUEST_BODY_BYTES` (default `1048576`, returning `413`). Kessler does not implement user authentication; AI `session_id` tokens isolate local conversation state only.
