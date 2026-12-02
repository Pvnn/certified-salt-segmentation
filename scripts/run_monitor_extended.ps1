# Survey monitor extended analyses (eval\e35_monitor_extended.py): guarantee intervals, monitor
# without the column statistic, mixed batches, MMD baseline. One GPU feature pass (~15 min),
# then CPU. Log: logs\e35_monitor_extended.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_monitor_extended.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
Push-Location (Join-Path $Root 'eval')
$env:PYTHONUNBUFFERED = '1'
& $python 'e35_monitor_extended.py' '--set' 'v2_mtl_cnaug_long' *> (Join-Path $Root 'logs\e35_monitor_extended.log')
"exit $LASTEXITCODE" | Out-File -FilePath (Join-Path $Root 'logs\e35_monitor_extended.log') -Append -Encoding utf8
Pop-Location
