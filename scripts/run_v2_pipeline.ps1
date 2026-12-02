# Train and evaluate the v2 (corrected-head) models, one variant at a time, so
# results for the main model are available after about 4.5 h instead of at the end.
#   - full evaluation (run_eval_set.ps1) for the variants in $FullEval
#   - loss-ablation rows only (e08_ablation.py) for the rest
# Resumable: finished training runs are skipped; evaluations are re-run.
# Progress: logs\v2_pipeline.log (plus logs\v2_sweep.log for training).
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_v2_pipeline.ps1
#        powershell -ExecutionPolicy Bypass -File .\run_v2_pipeline.ps1 -Recipe long   # sets v2_<variant>_long
param(
    [string[]]$Variants = @('mtl', 'mtl_cnaug', 'ce', 'ce_lovasz', 'mtl_ce'),
    [string[]]$FullEval = @('mtl', 'mtl_cnaug'),
    [int[]]$Seeds = @(0, 1, 2),
    [ValidateSet('base', 'long')][string]$Recipe = 'base'
)
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)

Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\v2_pipeline.log'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Tee-Object -FilePath $log -Append }

# Snapshot the code that produces every v2 number (the working tree is not committed).
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$snapDir = Join-Path $Root 'results\code_snapshots'
New-Item -ItemType Directory -Force -Path $snapDir | Out-Null
$snap = Join-Path $snapDir "v2_pipeline_$stamp.zip"
Compress-Archive -Force -DestinationPath $snap -Path @(
    'src', 'eval\*.py', 'scripts\train.py', 'scripts\run_v2_sweep.ps1', 'scripts\run_eval_set.ps1', 'scripts\run_v2_pipeline.ps1', 'scripts\run_long_test.ps1')
$commit = (git rev-parse HEAD) 2>$null
Log "pipeline start (recipe $Recipe); base commit $commit (dirty tree); code snapshot $snap"

$suffix = if ($Recipe -eq 'long') { '_long' } else { '' }
foreach ($variant in $Variants) {
    $runVariant = "$variant$suffix"   # scripts\train.py records long runs as '<variant>_long'
    Log "train $runVariant seeds $($Seeds -join ',')"
    & (Join-Path $Root 'scripts\run_v2_sweep.ps1') -Variants $variant -Seeds $Seeds -Recipe $Recipe
    $done = @($Seeds | Where-Object { Test-Path "results\train_runs\${runVariant}_seed$_.json" })
    if ($done.Count -eq 0) {
        Log "!!! no finished runs for $runVariant; skipping its evaluation"
        continue
    }
    if ($FullEval -contains $variant) {
        Log "full evaluation v2_$runVariant ($($done.Count) seeds)"
        & (Join-Path $Root 'scripts\run_eval_set.ps1') -Set "v2_$runVariant"
        if ($LASTEXITCODE -ne 0) { Log "!!! evaluation of v2_$runVariant failed (exit $LASTEXITCODE)" }
        else { Log "full evaluation v2_$runVariant done" }
    } else {
        Log "ablation rows v2_$runVariant"
        Push-Location (Join-Path $Root 'eval')
        & $python e08_ablation.py
        Pop-Location
        Log "ablation rows v2_$runVariant done (exit $LASTEXITCODE)"
    }
}
Log 'pipeline finished'
