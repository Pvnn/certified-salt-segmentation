# Qualitative figures (eval\e33_qualitative_figures.py): Fig_Qualitative_TGS.png and Fig_Qualitative_Shift.png
# for the deployed set, with colour bars and ensemble occlusion. GPU, a few minutes.
# Log: logs\e33_qualitative_figures.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_qualitative_figures.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path (Join-Path $Root 'eval')
$python = Join-Path $Root 'env\Scripts\python.exe'
New-Item -ItemType Directory -Force (Join-Path $Root 'logs') | Out-Null
Remove-Item Env:SALT_SPLIT -ErrorAction SilentlyContinue
$env:PYTHONUNBUFFERED = '1'
& $python 'e33_qualitative_figures.py' *> (Join-Path $Root 'logs\e33_qualitative_figures.log')
"exit $LASTEXITCODE" | Out-File -FilePath (Join-Path $Root 'logs\e33_qualitative_figures.log') -Append -Encoding utf8
