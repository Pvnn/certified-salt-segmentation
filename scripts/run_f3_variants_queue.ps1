# GPU queue, one job at a time: waits for the running job (process id -WaitPid) to end, then the
# F3 zero-shot variants (eval\e49_f3_zero_shot_variants.py, inference only) and the e34 re-run
# that saves per-tile outputs for e51 / e54 (eval\e34_f3_blocked.py --only-p --save-tiles).
# Each job: smoke first; a failed smoke skips that job. Log: logs\f3_variants_queue.log
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_f3_variants_queue.ps1 -WaitPid <pid>
param([int]$WaitPid = 0)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -Path (Join-Path $Root 'eval')
$python = Join-Path $Root 'env\Scripts\python.exe'
$log = Join-Path $Root 'logs\f3_variants_queue.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }
$env:PYTHONUNBUFFERED = '1'
Log "=== queue start, waiting for pid $WaitPid"
if ($WaitPid -gt 0) { while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 60 } }
Log 'previous job ended'

Log 'e49 smoke'
& $python 'e49_f3_zero_shot_variants.py' '--smoke' *> (Join-Path $Root 'logs\e49_smoke.log')
Log "e49 smoke exit $LASTEXITCODE"
if ($LASTEXITCODE -eq 0) {
    & $python 'e49_f3_zero_shot_variants.py' *> (Join-Path $Root 'logs\e49.log')
    Log "e49 finished, exit $LASTEXITCODE"
} else { Log '!!! e49 smoke failed, skipped' }

$tiles = Join-Path $Root 'results\cache\v2_mtl_cnaug_long\f3_blocked_tiles'
$tilesSmoke = Join-Path $Root 'results\cache\v2_mtl_cnaug_long\f3_blocked_tiles_smoke'
Log 'e34 re-run smoke'
& $python 'e34_f3_blocked.py' '--smoke' '--only-p' '--save-tiles' $tilesSmoke *> (Join-Path $Root 'logs\e34_rerun_smoke.log')
Log "e34 re-run smoke exit $LASTEXITCODE"
if ($LASTEXITCODE -eq 0) {
    & $python 'e34_f3_blocked.py' '--only-p' '--save-tiles' $tiles '--out-name' 'f3_blocked_rerun' *> (Join-Path $Root 'logs\e34_rerun.log')
    Log "e34 re-run finished, exit $LASTEXITCODE"
} else { Log '!!! e34 re-run smoke failed, skipped' }
Log '=== queue done'
