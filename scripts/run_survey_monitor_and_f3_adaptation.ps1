# Sixth framework queue: runs after run_shift_gate_augmented_rerun.ps1 has logged 'queue 5 finished'.
# F9 survey monitor, F10 few-label adaptation to F3. Designs fixed before any result.
# Steps run in sequence so the GPU and RAM are never shared; a failing step is logged and
# the queue continues.
# Log: logs\framework_queue6.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_survey_monitor_and_f3_adaptation.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\framework_queue6.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

Log 'waiting for run_shift_gate_augmented_rerun.ps1 to finish'
$fifth = Join-Path $Root 'logs\framework_queue5.log'
while (-not ((Test-Path $fifth) -and ((Get-Content $fifth -Tail 1) -match 'queue 5 finished'))) { Start-Sleep -Seconds 300 }
Log 'queue 5 finished; queue 6 start'

Push-Location (Join-Path $Root 'eval')
$steps = @(
    @('e27_survey_monitor.py', '--set', 'v2_mtl_long'),        # F9
    @('e28_f3_adapt.py', '--set', 'v2_mtl_long')               # F10
)
foreach ($step in $steps) {
    Log "=== $($step -join ' ')"
    & $python @step *> (Join-Path $Root "logs\$([IO.Path]::GetFileNameWithoutExtension($step[0])).log")
    Log "$($step[0]) exit $LASTEXITCODE"
}
Pop-Location
Log 'queue 6 finished'
