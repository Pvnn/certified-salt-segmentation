# Fixed MMD monitor re-evaluated on the clean protocol, with the new
# band-limited noise family (eval\e48_clean_monitor.py). GPU statistics pass, then CPU analysis.
# Smoke first, then the full run. Log: logs\clean_monitor.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_clean_monitor.ps1
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -Path (Join-Path $Root 'eval')
$python = Join-Path $Root 'env\Scripts\python.exe'
New-Item -ItemType Directory -Force (Join-Path $Root 'logs') | Out-Null
$log = Join-Path $Root 'logs\clean_monitor.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }
$env:PYTHONUNBUFFERED = '1'
Log '=== clean monitor start'
& $python 'e48_clean_monitor.py' '--smoke' '--recache' *> (Join-Path $Root 'logs\e48_smoke.log')
Log "smoke exit $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { Log '!!! smoke failed'; exit 1 }
& $python 'e48_clean_monitor.py' *> (Join-Path $Root 'logs\e48.log')
Log "clean monitor finished, exit $LASTEXITCODE"
