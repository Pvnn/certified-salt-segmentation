# Fourth framework queue: runs after run_shift_gate_augmented.ps1 has logged 'queue 3 finished'.
# Loss-ablation power check (V-G, A6): seeds 3 and 4 of ce_lovasz and mtl (long recipe), then
# the 5-seed comparison. The 3-seed sets (v2_<variant>) keep seeds 0-2 (eval/common.py
# model_set); seeds 3-4 enter only the v2_<variant>_5seed sets, so no other result changes.
# Log: logs\framework_queue4.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\run_loss_ablation_5seed.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\framework_queue4.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

Log 'waiting for run_shift_gate_augmented.ps1 to finish'
$third = Join-Path $Root 'logs\framework_queue3.log'
while (-not ((Test-Path $third) -and ((Get-Content $third -Tail 1) -match 'queue 3 finished'))) { Start-Sleep -Seconds 300 }
Log 'queue 3 finished; queue 4 start'

Log 'train ce_lovasz, mtl seeds 3,4 (long recipe)'
& (Join-Path $Root 'scripts\run_v2_sweep.ps1') -Variants ce_lovasz, mtl -Seeds 3, 4 -Recipe long
Log "training done (exit $LASTEXITCODE)"

Push-Location (Join-Path $Root 'eval')
$step = @('e23_ablation_compare.py', '--sets', 'v2_ce_lovasz_long_5seed', '--reference', 'v2_mtl_long_5seed', '--tag', '_5seed')
Log "=== $($step -join ' ')"
& $python @step
Log "e23 5-seed exit $LASTEXITCODE"
Pop-Location
Log 'queue 4 finished'
