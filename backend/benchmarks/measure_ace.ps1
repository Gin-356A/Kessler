# Run from backend. Each workload has its own fresh interpreter.
param([ValidateSet('cpu','gpu','ollama','admission')][string]$Mode, [int]$Hours=72)
$arguments = switch ($Mode) {
    'admission' { "-u -m benchmarks.admission $Hours" }
    'ollama' { '-u -m benchmarks.ollama_local' }
    default { "-u -m benchmarks.ace_profile $Mode 300 2" }
}
$shared = @()
try {
    $category = [System.Diagnostics.PerformanceCounterCategory]::new('GPU Adapter Memory')
    $shared = foreach ($instance in $category.GetInstanceNames()) {
        [System.Diagnostics.PerformanceCounter]::new('GPU Adapter Memory','Shared Usage',$instance)
    }
} catch { Write-Warning 'Shared GPU counters unavailable' }
$peaks = @{}
$clock = [Diagnostics.Stopwatch]::StartNew()
$info = [Diagnostics.ProcessStartInfo]::new((Resolve-Path '.\.venv314\Scripts\python.exe').Path, $arguments)
$info.WorkingDirectory = (Get-Location).Path
$info.UseShellExecute = $false
$info.CreateNoWindow = $true
$info.RedirectStandardOutput = $true
$info.RedirectStandardError = $true
$child = [Diagnostics.Process]::Start($info)
$stdout = $child.StandardOutput.ReadToEndAsync()
$stderr = $child.StandardError.ReadToEndAsync()
$ids = @($child.Id)
try {
    while (-not $child.HasExited) {
        if ($clock.Elapsed.TotalSeconds -gt 150) { throw 'Benchmark deadline exceeded' }
        # The Windows venv redirector starts a separate Python process.
        if ($ids.Count -eq 1) {
            $ids += @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($child.Id) AND Name='python.exe'" -ErrorAction Stop |
                ForEach-Object { $_.ProcessId })
        }
        $processes = @(Get-Process -Id $ids -ErrorAction SilentlyContinue) + @(Get-Process -Name 'ollama*' -ErrorAction SilentlyContinue)
        $totals = @{backendWS=0;backendPrivate=0;ollamaWS=0;ollamaPrivate=0}
        foreach ($item in $processes) {
            if ($item.Id -in $ids) { $key='backend' }
            elseif ($item.Name -like 'ollama*') { $key='ollama' }
            else { continue }
            $totals[$key+'WS'] += [double]$item.WorkingSet64
            $totals[$key+'Private'] += [double]$item.PrivateMemorySize64
        }
        $totals.combinedWS=$totals.backendWS+$totals.ollamaWS
        $totals.combinedPrivate=$totals.backendPrivate+$totals.ollamaPrivate
        foreach ($counter in $shared) { $totals.sharedAllAdapters += $counter.NextValue() }
        foreach ($key in $totals.Keys) {
            $peaks[$key] = [math]::Max([double]$peaks[$key],[math]::Round($totals[$key]/1MB,2))
        }
        Start-Sleep -Milliseconds 25
    }
} finally {
    if (-not $child.HasExited) {
        # Only stop the dedicated benchmark and its own venv interpreter.
        Get-CimInstance Win32_Process -Filter "ParentProcessId=$($child.Id) AND Name='python.exe'" |
            ForEach-Object { Stop-Process -Id $_.ProcessId }
        if (-not $child.HasExited) { $child.Kill() }
    }
    foreach ($counter in $shared) { $counter.Dispose() }
    $peaks | ConvertTo-Json -Compress
    $stdout.Result
    $stderr.Result
}
if ($child.ExitCode -ne 0) { throw "Benchmark failed ($($child.ExitCode))" }
