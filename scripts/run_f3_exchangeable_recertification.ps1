# Seventh framework queue: F10b exchangeable re-certification on F3 (design fixed before
# any result). About 1 h GPU.
# Log: logs\framework_queue7.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_f3_exchangeable_recertification.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\framework_queue7.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

Log 'queue 7 start'
Push-Location (Join-Path $Root 'eval')
$env:PYTHONUNBUFFERED = '1'
$steps = @(
    , @('e31_f3_exchangeable.py', '--set', 'v2_mtl_long')     # F10b
)
foreach ($step in $steps) {
    Log "=== $($step -join ' ')"
    & $python @step *> (Join-Path $Root "logs\$([IO.Path]::GetFileNameWithoutExtension($step[0])).log")
    Log "$($step[0]) exit $LASTEXITCODE"
}
Pop-Location
Log 'queue 7 finished'
