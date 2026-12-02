# Second framework queue: runs after run_framework_core_experiments.ps1 has logged 'queue finished'
# (that queue was already running when these steps were added). GPU work only, in order.
# Log: logs\framework_queue2.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_f3_zero_shot.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\framework_queue2.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

Log 'waiting for run_framework_core_experiments.ps1 to finish'
$first = Join-Path $Root 'logs\framework_queue.log'
while (-not ((Test-Path $first) -and ((Get-Content $first -Tail 1) -match 'queue finished'))) { Start-Sleep -Seconds 300 }
Log 'queue 1 finished; queue 2 start'

Push-Location (Join-Path $Root 'eval')
$steps = @(
    @('e21_f3_zero_shot.py', '--set', 'v2_mtl_long'),          # E7: real-survey shift (F3)
    @('e21_f3_zero_shot.py', '--set', 'v2_mtl_cnaug_long')     # does coherent-noise augmentation help on F3?
)
foreach ($step in $steps) {
    if (-not (Test-Path $step[0])) { Log "skip $($step[0]) (script missing)"; continue }
    Log "=== $($step -join ' ')"
    & $python @step
    Log "$($step[0]) $($step[2]) exit $LASTEXITCODE"
}
Pop-Location
Log 'queue 2 finished'
