# Kessler Production Deployment Closure Report — 2026-12-14

## Deployed Endpoints & Public Access Configuration

- **Public Frontend URL (Primary):** https://kessler-mu.vercel.app
- **Public Frontend Team Alias:** https://kessler-kessler10.vercel.app
- **Latest Vercel Deployment ID:** `dpl_7uTtjjjssQoB3KBXpkUJEGXZLhDE` (`kessler10/kessler`, Hobby plan, account `vectorr2006-3086`)
- **Public Backend URL (Cloudflare Quick Tunnel):** https://relaxation-pmc-barrier-casting.trycloudflare.com
- **Local Fallback Frontend:** http://127.0.0.1:4173 (`vite preview`, verified HTTP `200`)
- **Local Backend:** http://127.0.0.1:8000 (single worker managed by `Judge.ps1` + `backend/scripts/judge_server.py`)
- **Access Mode:** **Public Dashboard Access (`KESSLER_PUBLIC_ACCESS_MODE=1`, `KESSLER_REQUIRE_AUTH=0`)**
  - Judges and visitors access the full dashboard, Orbital Picture, Conjunctions, Maneuvers, Simulation Lab, Flight Director, Reports/PDF downloads, and read-only Sentinel status directly **without** entering a demo access code.
  - All sensitive/administrative endpoints (`/api/sentinel/telegram*`, `/api/sentinel/alerts*`, `/api/sentinel/imports/*`, `POST /api/sentinel/start|stop|scan-now|config|catalog/refresh`, `POST/DELETE /api/sentinel/watchlist*`, `POST /api/sentinel/internal-alerts/*/acknowledge`, `POST /api/compute/mode|probe`) remain strictly protected by `X-Kessler-Demo-Code` (HTTP `401` anonymously, without triggering any global login popup).

## Verification Matrix (Actual Observed Evidence)

| Verification Item | Status | Observed Evidence |
|---|---|---|
| **Passwordless Public Frontend (`https://kessler-mu.vercel.app/`)** | **PASS** | Fresh browser session loaded `Objects 2002` + 3D Earth canvas directly with **no** access-code popup, 0 JS console errors, 0 CORS errors, 0 unexpected 401/403/5xx responses. |
| **Deep Link, Conjunctions, Maneuvers & Simulation Lab** | **PASS** | `?tab=conjunctions&norad=47379` loaded directly; `Single vs All` (`47379`, 6 h, 25 km) reached `COMPLETE` (`2001/2001`); `Plan maneuver` bound cleanly; Simulation Lab `Load Archived Demo` loaded cleanly. |
| **Public PDF Report Download** | **PASS** | Reports rendered Section 1, Section 2, and Simulation Lab Dossier on `https://kessler-mu.vercel.app`; clicking **Download Simulation PDF** downloaded `kessler-simulation-sim_cb089c8a23154fec.pdf` with 0 errors. |
| **Sentinel Public Read-Only + Admin Protection** | **PASS** | Sentinel tab rendered read-only status with **no** global auth popup; anonymous calls to all 8 sensitive/admin endpoints returned HTTP `401`; authorized admin `GET /api/sentinel/telegram` returned HTTP `200` (`verified=true`). |
| **Stale/Invalid Token Resilience** | **PASS** *(API + unit test)* | Public endpoints returned HTTP `200` when sent `X-Kessler-Demo-Code: old-expired-invalid-token-999` (verified via public tunnel API + `test_public_access_mode_opens_dashboard_and_protects_admin_routes`). |
| **Multi-User / Independent Sessions** | **PASS** | Two independent browser tabs (`?tab=sentinel&norad=47379` and `?tab=flight-director`) and two independent `/api/ai/sessions` calls (`sc_SErxh` vs `N5AkNrOW`) operated cleanly without interference. |
| **Rate Limit, CORS, Body Limit & Disabled Docs** | **PASS** | `/docs` & `/openapi.json` HTTP `404`; disallowed CORS (`https://evil.example`) rejected; `>1 MB` POST HTTP `413`; rate limiter (`180 rpm`) active. |
| **All vs All Screening (Public Tunnel)** | **PASS** | `POST /api/collisions/jobs` (`all_pairs`, `1 h`, `120 s`, `15 km`) polled to `COMPLETE`, `2,003,001` pairs, `50` events. |
| **Ollama AI + RAG Through Public Backend** | **PASS** | `qwen3:4b-instruct` (`100% GPU`, `3,125/4,096 MiB` VRAM): `succeeded_grounded`, `reference_validated`, `LOW_MEMORY_LEXICAL_FALLBACK` (`15–18.3 s`), grounded NASA CARA handbook answer + live physics co-existence verified. |
| **Previously RAM-Blocked Compute Tests (4/4)** | **PASS** | Sequential pytest on `2,134 MiB` free RAM: `4 passed in 3.92s`. |
| **Telegram Pairing & Test Notification** | **PASS** | Authorized `POST /api/sentinel/telegram/test` delivered (`status=sent`, `attempts=1`, `alert_id=alrt_test_e2a21917843f`). |

## Restoring Full Access-Code Authentication (Reversible)

To re-enable the global demo access-code gate on all `/api/*` endpoints at any time:
```powershell
cd E:\Kessler
.\Judge.ps1 restart -Mode live -Origin https://kessler-mu.vercel.app -RequireAuth
```
To copy the DPAPI-protected admin/demo access code to clipboard locally:
```powershell
cd E:\Kessler
.\Judge.ps1 code
```

## Service Operations & Rollback

```powershell
cd E:\Kessler
.\Judge.ps1 verify
.\Quick.ps1 status

# Switch between LIVE demo and ARCHIVED FALLBACK (Dataset 75bafbb28162f599, Ref 2026-12-14T12:29:00Z)
.\Judge.ps1 restart -Mode live -Origin https://kessler-mu.vercel.app
.\Judge.ps1 restart -Mode archive -Origin https://kessler-mu.vercel.app

# Rollback to prior full-auth commit ae42ee7 if ever needed:
# .\Judge.ps1 restart -Mode live -Origin https://kessler-mu.vercel.app -RequireAuth
```
