# Third framework queue: runs after run_f3_zero_shot.ps1 has logged 'queue 2 finished'
# (queues 1 and 2 were already running when this step was added). GPU work only, in order.
# Log: logs\framework_queue3.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_shift_gate_augmented.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\framework_queue3.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

Log 'waiting for run_f3_zero_shot.ps1 to finish'
$second = Join-Path $Root 'logs\framework_queue2.log'
while (-not ((Test-Path $second) -and ((Get-Content $second -Tail 1) -match 'queue 2 finished'))) { Start-Sleep -Seconds 300 }
Log 'queue 2 finished; queue 3 start'

Push-Location (Join-Path $Root 'eval')
# leading comma: a one-step list must stay a list of arrays (PowerShell flattens @(@(...)))
$steps = @(
    , @('e17_shift_gate.py', '--set', 'v2_mtl_cnaug_long')     # F4 on the augmented model: does augmentation + gate close the gap?
)
foreach ($step in $steps) {
    if (-not (Test-Path $step[0])) { Log "skip $($step[0]) (script missing)"; continue }
    Log "=== $($step -join ' ')"
    & $python @step
    Log "$($step[0]) $($step[2]) exit $LASTEXITCODE"
}
Pop-Location
Log 'queue 3 finished'
