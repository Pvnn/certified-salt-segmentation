# F3 adaptation and re-certification with spatially blocked splits (eval\e34_f3_blocked.py):
# deployed model, then analysis model. About 1.5 h GPU each.
# Log: logs\f3_blocked.log (per-step output in logs\e34_f3_blocked_<set>.log)
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_f3_blocked_recertification.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\f3_blocked.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

Log 'f3 blocked start'
Push-Location (Join-Path $Root 'eval')
$env:PYTHONUNBUFFERED = '1'
foreach ($set in @('v2_mtl_cnaug_long', 'v2_mtl_long')) {
    Log "=== e34_f3_blocked.py --set $set"
    & $python 'e34_f3_blocked.py' '--set' $set *> (Join-Path $Root "logs\e34_f3_blocked_$set.log")
    Log "e34_f3_blocked.py --set $set exit $LASTEXITCODE"
}
Pop-Location
Log 'f3 blocked finished'
