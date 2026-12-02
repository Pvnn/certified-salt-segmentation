# Adaptation and re-certification under the harmful synthetic shifts on TGS
# (eval\e47_tgs_shift_adapt.py, deployed set v2_mtl_cnaug_long, default split).
# GPU smoke run first, then the full run (about 2.5 h). Log: logs\tgs_shift_adapt.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_tgs_shift_adapt.ps1
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -Path (Join-Path $Root 'eval')
$python = Join-Path $Root 'env\Scripts\python.exe'
New-Item -ItemType Directory -Force (Join-Path $Root 'logs') | Out-Null
$log = Join-Path $Root 'logs\tgs_shift_adapt.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }
$env:PYTHONUNBUFFERED = '1'
Log '=== tgs shift adapt start'
& $python 'e47_tgs_shift_adapt.py' '--smoke' *> (Join-Path $Root 'logs\e47_smoke.log')
Log "smoke exit $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { Log '!!! smoke failed'; exit 1 }
& $python 'e47_tgs_shift_adapt.py' *> (Join-Path $Root 'logs\e47.log')
Log "tgs shift adapt finished, exit $LASTEXITCODE"
