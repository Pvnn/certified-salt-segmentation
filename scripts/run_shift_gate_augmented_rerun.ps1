# Fifth framework queue: runs after run_loss_ablation_5seed.ps1 has logged 'queue 4 finished'.
# Re-runs the step queue 3 skipped on 2026-10-31 (one-step list flattened by PowerShell):
# F4 shift gate on the augmented model, then the framework tables for that set.
# Log: logs\framework_queue5.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_shift_gate_augmented_rerun.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\framework_queue5.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

Log 'waiting for run_loss_ablation_5seed.ps1 to finish'
$fourth = Join-Path $Root 'logs\framework_queue4.log'
while (-not ((Test-Path $fourth) -and ((Get-Content $fourth -Tail 1) -match 'queue 4 finished'))) { Start-Sleep -Seconds 300 }
Log 'queue 4 finished; queue 5 start'

Push-Location (Join-Path $Root 'eval')
$steps = @(
    @('e17_shift_gate.py', '--set', 'v2_mtl_cnaug_long'),
    @('e24_framework_tables.py', '--set', 'v2_mtl_cnaug_long')
)
foreach ($step in $steps) {
    Log "=== $($step -join ' ')"
    & $python @step
    Log "$($step[0]) $($step[2]) exit $LASTEXITCODE"
}
Pop-Location
Log 'queue 5 finished'
