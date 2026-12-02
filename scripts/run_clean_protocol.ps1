# Clean evaluation protocol (separate model-selection, calibration and test parts).
# Trains the deployed recipe (mtl_cnaug, long) on the clean split (SALT_SPLIT=clean: train 3000 /
# model selection 300 / calibration 300 / test 400, stratified by salt coverage, own seed),
# seeds 0, 1, 2 -> model set v2_mtl_cnaug_long_clean, then runs eval\e39_clean_protocol.py
# (test accuracy and calibration, RCPS/CRC fitted on calibration only, KS and MMD-7 monitors,
# held-out noise family). Finished seeds are skipped on a rerun.
# About 3 x 1.5 h training + 30-45 min evaluation. Log: logs\clean_protocol.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_clean_protocol.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)

Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
New-Item -ItemType Directory -Force (Join-Path $Root 'logs') | Out-Null
$log = Join-Path $Root 'logs\clean_protocol.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

$env:SALT_SPLIT = 'clean'
$set = 'v2_mtl_cnaug_long_clean'
Log "=== clean protocol start ($set)"
foreach ($seed in 0, 1, 2) {
    if (Test-Path "results\train_runs\mtl_cnaug_long_clean_seed$seed.json") {
        Log "skip training seed $seed (done)"
        continue
    }
    Log "train mtl_cnaug long clean seed $seed"
    & $python scripts\train.py --variant mtl_cnaug --seed $seed --recipe long --split clean *>> (Join-Path $Root "logs\clean_train_seed$seed.log")
    if ($LASTEXITCODE -ne 0) { Log "!!! training seed $seed failed (exit $LASTEXITCODE)"; exit 1 }
    Log "training seed $seed done"
}

Push-Location (Join-Path $Root 'eval')
Log "=== e39_clean_protocol.py --set $set"
& $python e39_clean_protocol.py --set $set *>> (Join-Path $Root 'logs\e39_clean_protocol.log')
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { Log "!!! e39 failed (exit $code)"; exit 1 }
Log 'clean protocol finished: results\clean_protocol_v2_mtl_cnaug_long_clean.json, results\clean_protocol_summary.md'
