# Run the full clean evaluation chain for one model set.
#   .\run_eval_set.ps1 -Set v2_mtl          # after run_v2_sweep.ps1 has finished that variant
#   .\run_eval_set.ps1 -Set legacy          # original checkpoints
# Steps: cache predictions -> calibration -> uncertainty/AUSE -> fusion -> OOD -> coherent-noise sweep
#        -> figures/tables -> loss-ablation table (all sets). About 45 min per set on an RTX 4050.
# v2 models are trained on a signed distance target, so fusion uses -Dtm signed by default.
param(
    [Parameter(Mandatory = $true)][string]$Set,
    [string]$Dtm = ''
)
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)

if (-not $Dtm) { $Dtm = if ($Set -eq 'legacy') { 'interior' } else { 'signed' } }
Set-Location -Path (Join-Path $Root 'eval')
$python = Join-Path $Root 'env\Scripts\python.exe'

$steps = @(
    @('e01_cache_predictions.py', '--set', $Set),
    @('e02_calibration.py', '--set', $Set),
    @('e05_uncertainty.py', '--set', $Set),
    @('e06_fusion.py', '--set', $Set, '--dtm', $Dtm),
    @('e07_ood.py', '--set', $Set),
    @('e10_coherent_noise.py', '--set', $Set),
    @('e11_attribution.py', '--set', $Set),   # CPU only, about 25 min
    @('e12_mc_mechanism.py', '--set', $Set),
    @('e13_boundary_calibration.py', '--set', $Set),
    @('e14_conformal.py', '--set', $Set),
    @('e15_selective.py', '--set', $Set),
    @('e16_head_consistency.py', '--set', $Set),
    @('e04_figures.py', '--set', $Set),
    @('e09_uq_figures.py', '--set', $Set),
    @('e08_ablation.py')   # across all sets; only new checkpoints are evaluated
)
foreach ($step in $steps) {
    Write-Host "=== $($step -join ' ')"
    & $python @step
    if ($LASTEXITCODE -ne 0) {
        Write-Host "!!! $($step[0]) failed (exit $LASTEXITCODE); stopping"
        exit $LASTEXITCODE
    }
}
