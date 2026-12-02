# Eighth framework queue (2026-10-31): the deployed model is the coherent-noise-augmented
# set v2_mtl_cnaug_long. Runs on it every framework experiment that so
# far exists only for v2_mtl_long, with the designs and reading rules already fixed
# (F7 band bias, F7 LTS, F6, F9, F10, F10b). Nothing is tuned anew.
# Steps run in sequence; a failing step is logged and the queue continues.
# Log: logs\framework_queue8.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_framework_deployed_model.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\framework_queue8.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

Log 'queue 8 start'
Push-Location (Join-Path $Root 'eval')
$env:PYTHONUNBUFFERED = '1'
$set = 'v2_mtl_cnaug_long'
$steps = @(
    @('e29_band_bias.py', '--set', $set),              # F7 band bias (CPU, cache)
    @('e19_local_ts.py', '--set', $set),               # F7 local temperature scaling
    @('e27_survey_monitor.py', '--set', $set),         # F9 survey monitor
    @('e28_f3_adapt.py', '--set', $set),               # F10 adaptation (about 1.7 h)
    @('e31_f3_exchangeable.py', '--set', $set),        # F10b exchangeable re-certification (about 45 min)
    @('e18_faithful_attribution.py', '--set', $set),   # F6 faithful attribution
    @('e24_framework_tables.py', '--set', $set),       # tables from whatever exists
    @('e25_pipeline_figure.py', '--with-aug', '--set', $set)
)
foreach ($step in $steps) {
    Log "=== $($step -join ' ')"
    & $python @step *> (Join-Path $Root "logs\$([IO.Path]::GetFileNameWithoutExtension($step[0]))_cnaug.log")
    Log "$($step[0]) exit $LASTEXITCODE"
}
Pop-Location
Log 'queue 8 finished'
