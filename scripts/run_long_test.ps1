# Recipe test (tracker item A3): is the v2 accuracy gap caused by too short a schedule?
# Trains mtl seed 0 with the 'long' recipe (max 80 epochs, plateau scheduler on val_mAP),
# then caches predictions, runs calibration (test mAP, HD95, ECE) and adds the row to
# results/ablation_table.md (set v2_mtl_long). Compare with mtl_seed0 (base recipe):
# best val mAP 0.797, test mAP 0.777, HD95 14.7.
# About 1.7 h training + 15 min evaluation. Log: logs\long_test.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_long_test.ps1
param([int]$Seed = 0, [string]$Variant = 'mtl')
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)

Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\long_test.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

$set = "v2_${Variant}_long"
if (Test-Path "results\train_runs\${Variant}_long_seed$Seed.json") {
    Log "skip training $set seed $Seed (done)"
} else {
    Log "train $set seed $Seed"
    & $python scripts\train.py --variant $Variant --seed $Seed --recipe long
    if ($LASTEXITCODE -ne 0) { Log "!!! training failed (exit $LASTEXITCODE)"; exit 1 }
    Log "training done"
}

Push-Location (Join-Path $Root 'eval')
foreach ($step in @(@('e01_cache_predictions.py', '--set', $set), @('e02_calibration.py', '--set', $set), @('e08_ablation.py'))) {
    Log "=== $($step -join ' ')"
    & $python @step
    if ($LASTEXITCODE -ne 0) { Log "!!! $($step[0]) failed (exit $LASTEXITCODE)"; Pop-Location; exit 1 }
}
Pop-Location
Log 'long test finished'
