# Starts run_review_queue.ps1 as an independent process (created through WMI, so it is not a
# child of the editor or terminal and keeps running when they close). Refuses to start a second
# runner while one is alive.
$Root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $Root 'logs\review_queue\runner.pid'
if (Test-Path $pidFile) {
    $old = Get-Content $pidFile
    if (Get-Process -Id $old -ErrorAction SilentlyContinue) { Write-Output "runner already running (pid $old)"; exit 0 }
}
$runner = Join-Path $Root 'scripts\run_review_queue.ps1'
$cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$runner`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $Root }
Write-Output "started: return $($r.ReturnValue), pid $($r.ProcessId)"
