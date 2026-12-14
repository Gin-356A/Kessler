param([ValidateSet("start","stop","restart","health","verify","code")][string]$Action="health",
      [ValidateSet("live","offline","archive")][string]$Mode="offline",
      [ValidatePattern("^https://[a-zA-Z0-9-]+\.vercel\.app$|^http://127\.0\.0\.1:4173$")]
      [string]$Origin="http://127.0.0.1:4173",
      [switch]$RequireAuth)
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
    $priorAuth=$env:KESSLER_REQUIRE_AUTH
    try {
        $env:KESSLER_DEMO_ACCESS_CODE=Read-JudgeCode
        $env:KESSLER_REQUIRE_AUTH=if ($RequireAuth) {"1"} else {"0"}
        $worker=Start-Process "$base\venv\Scripts\python.exe" -WorkingDirectory $base -ArgumentList "scripts/judge_server.py",$Mode,$Origin -WindowStyle Hidden -PassThru -RedirectStandardError "$data\judge.err.log" -RedirectStandardOutput "$data\judge.out.log"
    } finally { $env:KESSLER_DEMO_ACCESS_CODE=$prior; $env:KESSLER_REQUIRE_AUTH=$priorAuth }
    @{id=$worker.Id;time=$worker.StartTime.ToFileTimeUtc().ToString();mode=$Mode;origin=$Origin;requireAuth=[bool]$RequireAuth} | ConvertTo-Json | Set-Content $state
    for ($i=0;$i -lt 50;$i++) {
        if ($worker.HasExited) { throw "Startup failed. Inspect backend/data/judge.err.log locally." }
        try { Invoke-RestMethod "$url/ready" -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep -Milliseconds 500 }
    }
}
if (!$worker -or $worker.HasExited) { throw "No managed worker" }
$info=Get-Content $state -Raw | ConvertFrom-Json
if ($Action -eq "start" -and ($info.mode -ne $Mode -or $info.origin -ne $Origin -or [bool]$info.requireAuth -ne [bool]$RequireAuth)) { throw "Use restart to change mode, origin or access policy" }
$r=Invoke-RestMethod "$url/ready" -TimeoutSec 5
if ($r.total_tracked -lt 2000 -or !$r.session_store_initialized) { throw "Catalog/session check failed" }
if ($Action -ne "health") {
    $isLocked = [bool]$info.requireAuth
    foreach ($path in "/docs","/openapi.json") {
        try { Invoke-WebRequest -UseBasicParsing "$url$path" | Out-Null; throw "Unexpected public docs access" }
        catch { if ([int]$_.Exception.Response.StatusCode -ne 404) { throw } }
    }
    if ($isLocked) {
        foreach ($path in "/api/collisions/capabilities","/api/sentinel/status") {
            try { Invoke-WebRequest -UseBasicParsing "$url$path" | Out-Null; throw "Unexpected public access" }
            catch { if ([int]$_.Exception.Response.StatusCode -ne 401) { throw } }
        }
        $resp=Invoke-WebRequest -UseBasicParsing "$url/api/collisions/capabilities" -Headers @{"X-Kessler-Demo-Code"=(Read-JudgeCode);Origin=$info.origin} -MaximumRedirection 0
    } else {
        # Admin/Telegram endpoint must remain strictly protected (401) without admin code
        try { Invoke-WebRequest -UseBasicParsing "$url/api/sentinel/telegram" | Out-Null; throw "Unexpected public admin access" }
        catch { if ([int]$_.Exception.Response.StatusCode -ne 401) { throw } }
        # Public dashboard APIs must be directly accessible (200) with matching CORS
        $resp=Invoke-WebRequest -UseBasicParsing "$url/api/collisions/capabilities" -Headers @{Origin=$info.origin} -MaximumRedirection 0
        if ([int]$resp.StatusCode -ne 200) { throw "Public API check failed" }
    }
    if ($resp.Headers["Access-Control-Allow-Origin"] -ne $info.origin) { throw "CORS mismatch" }
}
$authLabel = if ([bool]$info.requireAuth) {"auth-locked"} else {"public-access"}
Write-Output "Ready $($info.mode) $authLabel $($info.origin) tracked=$($r.total_tracked)"
