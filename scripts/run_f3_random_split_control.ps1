# Random-split control for the F3 re-certification (eval\e36_f3_random_split_control.py), deployed model.
# About 70 min GPU. Log: logs\e36_f3_random_split_control.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_f3_random_split_control.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
Push-Location (Join-Path $Root 'eval')
$env:PYTHONUNBUFFERED = '1'
& $python 'e36_f3_random_split_control.py' '--set' 'v2_mtl_cnaug_long' *> (Join-Path $Root 'logs\e36_f3_random_split_control.log')
"exit $LASTEXITCODE" | Out-File -FilePath (Join-Path $Root 'logs\e36_f3_random_split_control.log') -Append -Encoding utf8
Pop-Location
