# F3 section-level re-certification and contiguous hold-out (eval\e41_f3_section_level.py), deployed set.
# Queued behind the clean protocol: waits (poll every 60 s) until logs\clean_protocol.log has, after its
# last '=== clean protocol start' line, a line with 'finished' or 'exit' (success: 'clean protocol
# finished: ...'; failure: '!!! ... (exit N)'), and nvidia-smi shows no compute process. Then a GPU
# smoke run (5 steps, no output), then the full run (9 fine-tunes of 3 members, about 1.5 h).
# Log: logs\f3_section_level.log (per-step output in logs\e41_f3_section_level*.log)
#
# Usage: powershell -ExecutionPolicy Bypass -File .\scripts\run_f3_section_level.ps1
$Root = Split-Path -Parent $PSScriptRoot   # repository root (this script lives in scripts\)
Set-Location -Path $Root
$python = Join-Path $Root 'env\Scripts\python.exe'
New-Item -ItemType Directory -Force (Join-Path $Root 'logs') | Out-Null
$log = Join-Path $Root 'logs\f3_section_level.log'
$wait = Join-Path $Root 'logs\clean_protocol.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

function CleanDone {
    if (-not (Test-Path $wait)) { return $false }
    $lines = @(Get-Content $wait)
    $start = -1
    for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i] -match '=== clean protocol start') { $start = $i } }
    if ($start -lt 0) { return $false }
    for ($i = $start + 1; $i -lt $lines.Count; $i++) { if ($lines[$i] -match 'finished|exit') { return $true } }
    return $false
}

function GpuBusy {
    $apps = & nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>$null
    return [bool](($apps | Where-Object { $_ -match '\d' }) -ne $null)
}

Log "queued; waiting for $wait to finish and the GPU to be free (PID $PID)"
while (-not (CleanDone)) { Start-Sleep -Seconds 60 }
Log 'clean protocol log reports finished/exit; waiting for a free GPU'
while (GpuBusy) { Start-Sleep -Seconds 60 }
Log 'GPU free; starting'

Remove-Item Env:SALT_SPLIT -ErrorAction SilentlyContinue   # default split, as in e34
$env:PYTHONUNBUFFERED = '1'
Push-Location (Join-Path $Root 'eval')
Log '=== e41_f3_section_level.py --smoke'
& $python 'e41_f3_section_level.py' '--set' 'v2_mtl_cnaug_long' '--smoke' *> (Join-Path $Root 'logs\e41_f3_section_level_smoke.log')
$code = $LASTEXITCODE
Log "smoke exit $code"
if ($code -ne 0) { Pop-Location; Log '!!! smoke failed; full run not started'; exit 1 }
Log '=== e41_f3_section_level.py --set v2_mtl_cnaug_long'
& $python 'e41_f3_section_level.py' '--set' 'v2_mtl_cnaug_long' *> (Join-Path $Root 'logs\e41_f3_section_level.log')
$code = $LASTEXITCODE
Pop-Location
Log "e41 exit $code"
if ($code -eq 0) { Log 'f3 section level finished: results\f3_section_level_v2_mtl_cnaug_long.json' }
