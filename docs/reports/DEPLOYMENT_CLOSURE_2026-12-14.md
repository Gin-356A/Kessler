# Kessler Production Deployment Closure Report — 2026-12-14

## Deployed Endpoints & Revision

- **Public Frontend URL (Primary):** https://kessler-mu.vercel.app
- **Public Frontend Team Alias:** https://kessler-kessler10.vercel.app
- **Latest Vercel Deployment ID:** `dpl_EKWG2AYbQ8ZbqW1ajofTQhWF4ovk` (`kessler10/kessler`, Hobby plan, account `vectorr2006-3086`)
- **Public Backend URL (Cloudflare Quick Tunnel):** https://relaxation-pmc-barrier-casting.trycloudflare.com
- **Local Fallback Frontend:** http://127.0.0.1:4173 (`vite preview`, verified HTTP `200`)
- **Local Backend:** http://127.0.0.1:8000 (single worker managed by `Judge.ps1` + `backend/scripts/judge_server.py`)

## Closure Verification Results (Actual Observed Evidence)

| Verification Item | Status | Observed Evidence |
|---|---|---|
| **Public HTTPS Frontend & Auth Gate** | **PASS** | `https://kessler-mu.vercel.app/` HTTP `200`, 0 JS console errors, 0 CORS errors, 0 5xx errors; invalid code displays inline `role="alert"` (`"Invalid demo access code. Please check the code and try again."`). |
| **Public Tunnel Security** | **PASS** | `/ready` HTTP `200`; anon & bad-code `/api/*` HTTP `401`; `/docs` & `/openapi.json` HTTP `404`; disallowed CORS rejected; `>1 MB` body HTTP `413`. |
| **All vs All Screening (Public Tunnel)** | **PASS** | `POST /api/collisions/jobs` (`all_pairs`, `1 h`, `120 s`, `15 km`) polled to completion: `completeness=complete`, `2,003,001` eligible pairs, `50` events. |
| **Single vs All Live & Archived Screening** | **PASS** | Live `47379` (`6 h`, `25 km`, `60 s`): `COMPLETE`, `10` events. Archived `75bafbb28162f599` (`12:29Z`): `COMPLETE`, `9` events. |
| **Archived Maneuver Optimization (Public Tunnel)** | **PASS** | `47379` vs `47656` (`2.2428 km` miss, TCA `14:07:06Z`, Target `4 km`, `-75m` to `-15m`, `0.05–1 m/s`, `4 h`, `Central + J2`, `24` cand): `screened_candidate_meets_modeled_constraints`, `4/24` suitable, `0.3938 m/s`, `+3.052 km`, `0` secondary conflicts (`2001/2001`). |
| **Telegram Pairing & Test Notification** | **PASS** | `GET /api/sentinel/telegram` verified (`configured=true`, `enabled=true`, `verified=true`); `POST /api/sentinel/telegram/test` delivered (`status=sent`, `attempts=1`, `alert_id=alrt_test_e2a21917843f`). |
| **Local Fallback (`http://127.0.0.1:4173`)** | **PASS** | HTTP `200` confirmed while `Judge.ps1` allows both `https://kessler-mu.vercel.app` and `http://127.0.0.1:4173` CORS origins. |
| **Ollama AI Through Public Website** | **BLOCKED (Host RAM)** | `GET /api/ai/status?probe_provider=true` verified `qwen3:4b-instruct` on `127.0.0.1:11434` (`3,962/4,096 MiB` free VRAM), but host free RAM was `591–786 MiB` (`< 1,792 MiB` ACE cold-load floor) due to open desktop apps (VS Code ~865 MB, Chrome ~687 MB, Edge ~179 MB). ACE safely returned HTTP `429`. Close unused desktop apps before demo for `>= 2 GB` free RAM. |
| **Authenticated Public Browser Session & Public PDF Download** | **BLOCKED (Credential Policy)** | DPAPI demo access code (`judge.dpapi`) is intentionally never injected into logged browser-agent prompts. Backend archived workflow was verified end-to-end over the public HTTPS tunnel using DPAPI strictly in memory; client-side jsPDF export was previously verified locally. |

## Demo Access Code (Local DPAPI Protected)

```powershell
cd E:\Kessler
.\Judge.ps1 code
```

## Service Startup, Mode Switch & Quick Tunnel Recovery

```powershell
cd E:\Kessler
.\Judge.ps1 health
.\Quick.ps1 status

# Live mode (default for tomorrow's judge demo)
.\Judge.ps1 restart -Mode live -Origin https://kessler-mu.vercel.app

# Archived fallback mode (Dataset 75bafbb28162f599, Ref 2026-12-14T12:29:00Z)
.\Judge.ps1 restart -Mode archive -Origin https://kessler-mu.vercel.app

# If Quick Tunnel URL changes after cloudflared restart:
.\Quick.ps1 start
cd E:\Kessler\frontend
npx --no-install vercel env rm VITE_API_BASE_URL production --yes
"https://<new-tunnel>.trycloudflare.com" | npx --no-install vercel env add VITE_API_BASE_URL production
npx --no-install vercel --prod --yes
```
