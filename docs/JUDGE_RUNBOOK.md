# Kessler judge operations

Production is https://kessler-mu.vercel.app on kessler10/kessler (Hobby).
The API runs on this laptop. Keep it plugged in with the lid open.
Use PowerShell under the same Windows account. The normal site has no login.
Never paste the admin code into Vercel. Telegram pairing remains local.

## Check or recover

```powershell
Set-Location E:\Kessler
$site = 'https://kessler-mu.vercel.app'
.\Judge.ps1 health
.\Judge.ps1 verify
.\Quick.ps1 status
ollama ps
```

If only the backend needs recovery, leave the tunnel running. Finish active
jobs before restarting. In-memory simulations, job IDs and AI sessions expire.

```powershell
.\Judge.ps1 restart live $site
.\Judge.ps1 verify
```

After a laptop reboot or tunnel loss, use the following sequence. A new Quick
Tunnel hostname requires a new frontend build. Never publish a failed probe.
Local DNS may need several minutes before the new name resolves.

```powershell
Set-Location E:\Kessler
$ErrorActionPreference = 'Stop'
$site = 'https://kessler-mu.vercel.app'
if (!(Get-Process ollama -ErrorAction SilentlyContinue)) {
    Start-Process ollama.exe -ArgumentList 'serve' -WindowStyle Hidden
    Start-Sleep -Seconds 4
}
ollama list
.\Judge.ps1 start live $site
.\Judge.ps1 verify
.\Quick.ps1 start
$api = .\Quick.ps1 status
if ($api -notmatch '^https://[a-z0-9-]+\.trycloudflare\.com$') { throw 'Check tunnel' }
if ((Invoke-RestMethod "$api/ready").status -ne 'ready') { throw 'API unavailable' }
Push-Location frontend
try {
    npx.cmd --offline vercel env add VITE_API_BASE_URL production --value $api --force --yes --scope kessler10
    if ($LASTEXITCODE) { throw 'Check CLI authentication and environment' }
    npx.cmd --offline vercel deploy --prod --yes --scope kessler10
    if ($LASTEXITCODE) { throw 'Deployment failed' }
} finally { Pop-Location }
```

Use `.\Quick.ps1 stop` before `.\Judge.ps1 stop` for a planned shutdown.
Never leave a tunnel pointing at a development server. Free Quick Tunnels
have no uptime guarantee. The client polls background jobs. A browser
timeout is not evidence that the calculation stopped. Check job state first.
If OOM protection rejects work, let current work finish, close unused apps
and use one Single vs all job. Keep the RAM checks enabled. Check
`backend/data/judge.log` locally. No need to rebuild the catalog or RAG.

## Demonstration

All timestamps below are UTC. Reopen or reload the page after changing mode.
Use Orbital Picture to search the primary NORAD ID. Open Conjunctions,
Parameters, Single vs all. Set the horizon, 25 km threshold and 60 s step.
Require complete coverage and inspect freshness. Choose the exact pair and
TCA. Select Plan maneuver, verify target spacecraft and burn timestamps,
then Run assessment. Check candidate outcomes, baseline, secondary conflicts
and model disagreement. Use Intelligence for the bound assessment. In
Simulation Lab generate from that conjunction and open Reports for the PDF.
Simulation Lab independently propagates a burn and can differ from the
optimizer. Mode B fragmentation is illustrative. No maneuver is executed.

* **Live** uses `.\Judge.ps1 restart live $site`. Start with NORAD 47379,
  six hours. Alternatives include 47632, 47656 and 48112. Select a future
  TCA with at least 75 minutes of lead time plus setup time. Use TCA minus
  75 to minus 15 minutes, 0.05 to 1 m/s, four hours from the latest burn,
  Central + J2, default profile, 24 candidate cap. Choose a target above
  nominal. On December 14 the 47379/47656 event at 20:21:45.884205 used
  11 km. That event will have passed before judging. Do not reuse it live.
  High examples for December 15 were 48318/48441 at 08:52:35.871343
  (16 hours from the audit) and 46051/48303 at 10:27:41.120194 (17 hours).
  They failed model agreement. Refresh the actual screen before discussion.
  An incomplete scan cannot establish absence of risk. Recovery checks a
  separate six-hour window around the selected TCA. It cannot restore
  coverage of the full parent interval.
* **Archive** uses `.\Judge.ps1 restart archive $site`. This switches the
  shared service for everyone. It uses the frozen local catalog and two
  imported records, isolated Sentinel state and disabled Telegram. Confirm
  the archive banner, reference 2026-12-14 12:29 and dataset 75bafbb28162f599.
  Screen 47379 for six hours. Choose 47656 at 14:07:06.776740, not the
  earlier 12:33 encounter. Target 4 km. Use 12:52:06.776740 through
  13:52:06.776740 on December 14 with the same remaining inputs as above.
  Generate from the conjunction. The separate Load Archived Demo button
  opens a different December 8 fixture. Restore live mode after replay.
* **Local** works without Vercel. Use the existing local build without
  VITE_API_BASE_URL. Stop the tunnel first if deliberately going offline.
  Run `.\Judge.ps1 restart archive` or `.\Judge.ps1 restart offline`.
  In frontend run `npm.cmd run preview -- --host 127.0.0.1 --port 4173 --strictPort`
  if the preview is stopped. Open http://127.0.0.1:4173. Use the frozen
  archive when offline. Offline cached positions can be stale.

## Rollback

For a coordinated rollback, stop the tunnel and worker, ensure Git is clean,
then use `git switch --detach 95aa757` for the pre-audit public deployment.
Run the reboot sequence to rebuild with the current tunnel address.
Return with `git switch main`. The older rollback/judge-2cc2167 branch is
a separate stabilized code reference without these public launch scripts.
Keep backend/data, backend/.env, model files, Chroma and frontend/.vercel
in place. Never reset or clean ignored files. For a frontend-only rollback
with the same tunnel address, use the Vercel deployment history and verify
backend compatibility before promotion.
