# F3 adaptation and re-certification (eval\e34_f3_blocked.py) with the clean-protocol models
# (set v2_mtl_cnaug_long_clean, SALT_SPLIT=clean so TGS replay and TGS test use the clean split).
# GPU smoke run first, then the full run (about 1.5 h). Log: logs\f3_clean.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_f3_clean.ps1
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -Path (Join-Path $Root 'eval')
$python = Join-Path $Root 'env\Scripts\python.exe'
New-Item -ItemType Directory -Force (Join-Path $Root 'logs') | Out-Null
$log = Join-Path $Root 'logs\f3_clean.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }
$env:SALT_SPLIT = 'clean'
$env:PYTHONUNBUFFERED = '1'
Log '=== f3 clean start'
& $python 'e34_f3_blocked.py' '--set' 'v2_mtl_cnaug_long_clean' '--smoke' *> (Join-Path $Root 'logs\e34_f3_clean_smoke.log')
Log "smoke exit $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { Log '!!! smoke failed (exit 1)'; exit 1 }
& $python 'e34_f3_blocked.py' '--set' 'v2_mtl_cnaug_long_clean' *> (Join-Path $Root 'logs\e34_f3_clean.log')
Log "f3 clean finished, exit $LASTEXITCODE"
