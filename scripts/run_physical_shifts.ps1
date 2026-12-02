# Physically motivated shifts (phase rotation, vertical band-pass, vertical
# resampling) for the fixed monitor on the clean protocol (eval\e53_physical_shifts.py).
# Smoke first, then the full run. Log: logs\physical_shifts.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_physical_shifts.ps1
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -Path (Join-Path $Root 'eval')
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\physical_shifts.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }
$env:PYTHONUNBUFFERED = '1'
Log '=== physical shifts start'
& $python 'e53_physical_shifts.py' '--smoke' *> (Join-Path $Root 'logs\e53_smoke.log')
Log "smoke exit $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { Log '!!! smoke failed'; exit 1 }
& $python 'e53_physical_shifts.py' *> (Join-Path $Root 'logs\e53.log')
Log "physical shifts finished, exit $LASTEXITCODE"
