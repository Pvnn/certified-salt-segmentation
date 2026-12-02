# GPU work for the framework extension.
# Waits until run_v2_pipeline.ps1 -Recipe long has logged 'pipeline finished', so the GPU
# is never shared, then runs in order. Steps whose script does not exist yet are skipped
# and logged, so the queue can be started before every script is written; re-running the
# queue later picks them up (finished training runs are skipped).
# Log: logs\framework_queue.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_framework_core_experiments.ps1
param([switch]$NoWait)
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)

Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\framework_queue.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

if (-not $NoWait) {
    Log 'waiting for the long-recipe sweep to finish'
    while ($true) {
        $last = Get-Content (Join-Path $Root 'logs\v2_pipeline.log') -Tail 1
        if ($last -match 'pipeline finished') { break }
        Start-Sleep -Seconds 300
    }
}
Log 'sweep finished; queue start'

# F5: spatially varying label smoothing, 3 seeds, long recipe, full evaluation (set v2_mtl_svls_long)
Log 'F5 train + evaluate mtl_svls (long recipe)'
& (Join-Path $Root 'scripts\run_v2_pipeline.ps1') -Variants mtl_svls -FullEval mtl_svls -Recipe long
Log "F5 done (exit $LASTEXITCODE)"

# E1 and the GPU parts of F3/F4/F6/F7, from eval\
Push-Location (Join-Path $Root 'eval')
$steps = @(
    @('e03_throughput.py', '--set', 'v2_mtl_long'),            # E1
    @('e17_shift_gate.py', '--set', 'v2_mtl_long'),            # F4 + edge-head part of F3
    @('e19_local_ts.py', '--set', 'v2_mtl_long'),              # F7
    @('e18_faithful_attribution.py', '--set', 'v2_mtl_long')   # F6 (CPU-heavy, last)
)
foreach ($step in $steps) {
    if (-not (Test-Path $step[0])) { Log "skip $($step[0]) (script not written yet)"; continue }
    Log "=== $($step -join ' ')"
    & $python @step
    Log "$($step[0]) exit $LASTEXITCODE"
}
Pop-Location
Log 'queue finished'
