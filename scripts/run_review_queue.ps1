# Sequential GPU job queue for the clean-protocol runs (10 label draws, distance curve, re-runs).
# Jobs are lines in logs\review_queue.txt:  name | script.py arg1 arg2 ...   (# = comment)
# The file is re-read after every job, so jobs can be appended while the queue runs.
# A job is skipped once logs\review_queue\<name>.done exists; a failed job writes <name>.failed
# and the queue moves on. Every job runs from eval\ with SALT_SPLIT=clean.
#
# Start detached (survives closing the editor):
#   powershell -ExecutionPolicy Bypass -File .\scripts\start_review_queue.ps1
$Root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $Root 'env\Scripts\python.exe'
$queue = Join-Path $Root 'logs\review_queue.txt'
$state = Join-Path $Root 'logs\review_queue'
New-Item -ItemType Directory -Force $state | Out-Null
$log = Join-Path $Root 'logs\review_queue.log'
function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

$env:SALT_SPLIT = 'clean'
$env:PYTHONUNBUFFERED = '1'
Set-Location -Path (Join-Path $Root 'eval')
"$PID" | Out-File -FilePath (Join-Path $state 'runner.pid') -Encoding ascii
Log "=== queue runner start (pid $PID)"

while ($true) {
    $next = $null
    foreach ($line in (Get-Content -Path $queue -Encoding utf8)) {
        $t = $line.Trim()
        if ($t -eq '' -or $t.StartsWith('#')) { continue }
        $parts = $t.Split('|', 2)
        $name = $parts[0].Trim()
        if ((Test-Path (Join-Path $state "$name.done")) -or (Test-Path (Join-Path $state "$name.failed"))) { continue }
        $next = @{ name = $name; cmd = $parts[1].Trim() }
        break
    }
    if ($null -eq $next) { break }
    $argv = $next.cmd -split '\s+'
    $jobLog = Join-Path $state "$($next.name).log"
    Log "start $($next.name): $($next.cmd)"
    $t0 = Get-Date
    & $python @argv *> $jobLog
    $code = $LASTEXITCODE
    $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    if ($code -eq 0) {
        "exit 0, $min min" | Out-File -FilePath (Join-Path $state "$($next.name).done") -Encoding ascii
        Log "done $($next.name) ($min min)"
    } else {
        "exit $code, $min min" | Out-File -FilePath (Join-Path $state "$($next.name).failed") -Encoding ascii
        Log "!!! failed $($next.name) exit $code ($min min)"
    }
}
Log '=== queue empty, runner exits'
Remove-Item -Force (Join-Path $state 'runner.pid') -ErrorAction SilentlyContinue
