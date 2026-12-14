param([ValidateSet("start","stop","restart","health","verify","code")][string]$Action="health",
      [ValidateSet("live","offline","archive")][string]$Mode="offline",
      [ValidatePattern("^https://[a-zA-Z0-9-]+\.vercel\.app$|^http://127\.0\.0\.1:4173$")]
      [string]$Origin="http://127.0.0.1:4173")
$ErrorActionPreference="Stop"
$base="$PSScriptRoot\backend"
$data="$base\data"
$key="$data\judge.dpapi"
$state="$data\judge.pid.json"
$url="http://127.0.0.1:8000"
function Get-JudgeWorker {
    if (Test-Path $state) {
        $info=Get-Content $state -Raw | ConvertFrom-Json
        $proc=Get-Process -Id $info.id -ErrorAction SilentlyContinue
        if ($proc -and $proc.StartTime.ToFileTimeUtc().ToString() -eq $info.time) { return $proc }
    }
}
function Read-JudgeCode {
    $secure=Get-Content $key | ConvertTo-SecureString
    return [Net.NetworkCredential]::new("",$secure).Password
}
if ($Action -eq "code") { Set-Clipboard -Value (Read-JudgeCode); return }
$worker=Get-JudgeWorker
if ($Action -in "stop","restart") {
    if ($worker) {
        New-Item "$data\judge.stop" -ItemType File -Force | Out-Null
        if (!$worker.WaitForExit(130000)) { throw "Still draining. Check active jobs." }
    }
    if ($Action -eq "stop") { return }
    $worker=$null
}
if ($Action -in "start","restart" -and !$worker) {
    if (!(Test-Path $key)) {
        $bytes=New-Object byte[] 24
        [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
        [Convert]::ToBase64String($bytes) | ConvertTo-SecureString -AsPlainText -Force | ConvertFrom-SecureString | Out-File $key -NoClobber
    }
    $prior=$env:KESSLER_DEMO_ACCESS_CODE
    try {
        $env:KESSLER_DEMO_ACCESS_CODE=Read-JudgeCode
        $worker=Start-Process "$base\venv\Scripts\python.exe" -WorkingDirectory $base -ArgumentList "scripts/judge_server.py",$Mode,$Origin -WindowStyle Hidden -PassThru -RedirectStandardError "$data\judge.err.log" -RedirectStandardOutput "$data\judge.out.log"
    } finally { $env:KESSLER_DEMO_ACCESS_CODE=$prior }
    @{id=$worker.Id;time=$worker.StartTime.ToFileTimeUtc().ToString();mode=$Mode;origin=$Origin} | ConvertTo-Json | Set-Content $state
    for ($i=0;$i -lt 50;$i++) {
        if ($worker.HasExited) { throw "Startup failed. Inspect backend/data/judge.err.log locally." }
        try { Invoke-RestMethod "$url/ready" -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep -Milliseconds 500 }
    }
}
if (!$worker -or $worker.HasExited) { throw "No managed worker" }
$info=Get-Content $state -Raw | ConvertFrom-Json
if ($Action -eq "start" -and ($info.mode -ne $Mode -or $info.origin -ne $Origin)) { throw "Use restart to change mode or origin" }
$r=Invoke-RestMethod "$url/ready" -TimeoutSec 5
if ($r.total_tracked -lt 2000 -or !$r.session_store_initialized) { throw "Catalog/session check failed" }
if ($Action -ne "health") {
    foreach ($path in "/api/collisions/capabilities","/api/sentinel/status","/docs","/openapi.json") {
        $expected=if ($path.StartsWith("/api/")) {401} else {404}
        try { Invoke-WebRequest -UseBasicParsing "$url$path" | Out-Null; throw "Unexpected public access" }
        catch { if ([int]$_.Exception.Response.StatusCode -ne $expected) { throw } }
    }
    $resp=Invoke-WebRequest -UseBasicParsing "$url/api/collisions/capabilities" -Headers @{"X-Kessler-Demo-Code"=(Read-JudgeCode);Origin=$info.origin} -MaximumRedirection 0
    if ($resp.Headers["Access-Control-Allow-Origin"] -ne $info.origin) { throw "CORS mismatch" }
}
Write-Output "Ready $($info.mode) $($info.origin) tracked=$($r.total_tracked)"
