param([ValidateSet("start","stop","status")][string]$Action="status")
$ErrorActionPreference="Stop"
$data="$PSScriptRoot\backend\data"
$state="$data\quick.json"
$log="$data\quick.log"
$worker=$null
if (Test-Path $state) {
    $record=Get-Content $state -Raw | ConvertFrom-Json
    $worker=Get-Process -Id $record.id -ErrorAction SilentlyContinue
    if ($worker -and ($worker.Name -ne "cloudflared" -or $worker.StartTime.ToFileTimeUtc().ToString() -ne $record.time)) { $worker=$null }
}
if ($Action -eq "stop") {
    if ($worker) { $worker.Kill(); $worker.WaitForExit() }
    return
}
if ($Action -eq "start" -and !$worker) {
    & "$PSScriptRoot\Judge.ps1" verify
    $worker=Start-Process cloudflared.exe -ArgumentList "tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8000" -WindowStyle Hidden -PassThru -RedirectStandardError $log -RedirectStandardOutput "$data\quick.out.log"
    @{id=$worker.Id;time=$worker.StartTime.ToFileTimeUtc().ToString()} | ConvertTo-Json | Set-Content $state
}
if (!$worker) { throw "Tunnel is stopped" }
for ($i=0;$i -lt 45;$i++) {
    if ($worker.HasExited) { throw "Check backend/data/quick.log" }
    $match=Select-String -Path $log -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -First 1
    if ($match) {
        $url=$match.Matches[0].Value
        try {
            $ready=Invoke-RestMethod "$url/ready" -TimeoutSec 5 -MaximumRedirection 0
            if ($ready.status -eq "ready") { Write-Output $url; return }
        } catch { }
    }
    Start-Sleep -Seconds 1
}
throw "Public readiness failed"
