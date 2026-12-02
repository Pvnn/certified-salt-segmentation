# Loss-ablation sweep for the v2 (corrected-head) models. About 1 h per run on
# an RTX 4050 6 GB, so the default 15 runs (5 variants x 3 seeds) take roughly 15 h.
# Resumable: a run whose results\train_runs\<variant>_seed<seed>.json exists is skipped.
#
# Usage (PowerShell, from any folder):
#   .\run_v2_sweep.ps1                                   # all variants, seeds 0 1 2
#   .\run_v2_sweep.ps1 -Variants mtl -Seeds 0,1,2        # main model only (about 3 h)
#   .\run_v2_sweep.ps1 -Recipe long                      # up to 80 epochs, scheduler on val_mAP (about 1.5 h per run)
# If scripts are blocked: powershell -ExecutionPolicy Bypass -File .\run_v2_sweep.ps1
param(
    [string[]]$Variants = @('mtl', 'mtl_cnaug', 'ce', 'ce_lovasz', 'mtl_ce'),
    [int[]]$Seeds = @(0, 1, 2),
    [ValidateSet('base', 'long')][string]$Recipe = 'base'
)
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)

Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$sweepLog = Join-Path $Root 'logs\v2_sweep.log'
New-Item -ItemType Directory -Force -Path (Split-Path $sweepLog) | Out-Null

$suffix = if ($Recipe -eq 'long') { '_long' } else { '' }
foreach ($variant in $Variants) {
    $runVariant = "$variant$suffix"   # scripts\train.py records long runs as '<variant>_long'
    foreach ($seed in $Seeds) {
        $done = Join-Path $Root "results\train_runs\${runVariant}_seed${seed}.json"
        if (Test-Path $done) {
            Write-Host "skip $runVariant seed $seed (done)"
            continue
        }
        $start = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
        "=== $runVariant seed $seed start $start" | Tee-Object -FilePath $sweepLog -Append
        & $python scripts\train.py --variant $variant --seed $seed --recipe $Recipe
        $status = if ($LASTEXITCODE -eq 0) { 'ok' } else { "FAILED (exit $LASTEXITCODE)" }
        $end = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
        "=== $runVariant seed $seed end $end $status" | Tee-Object -FilePath $sweepLog -Append
    }
}
