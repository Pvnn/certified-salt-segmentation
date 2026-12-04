# Pause or resume the review queue without losing in-memory progress.
#   powershell -File scripts\pause_queue.ps1 suspend
#   powershell -File scripts\pause_queue.ps1 resume
# Suspends (or resumes) the queue runner and every descendant process (the running Python job),
# using NtSuspendProcess / NtResumeProcess. A suspended job keeps its RAM and GPU memory.
param([Parameter(Mandatory = $true)][ValidateSet('suspend', 'resume')][string]$Action)
$Root = Split-Path -Parent $PSScriptRoot
$runnerPid = [int](Get-Content (Join-Path $Root 'logs\review_queue\runner.pid'))
Add-Type -Namespace Native -Name Proc -MemberDefinition @'
[DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr h);
[DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h);
[DllImport("kernel32.dll")] public static extern IntPtr OpenProcess(int access, bool inherit, int pid);
[DllImport("kernel32.dll")] public static extern bool CloseHandle(IntPtr h);
'@
$all = Get-CimInstance Win32_Process
$ids = New-Object System.Collections.Generic.List[int]
$ids.Add($runnerPid)
for ($i = 0; $i -lt $ids.Count; $i++) {
    foreach ($c in ($all | Where-Object { $_.ParentProcessId -eq $ids[$i] -and $_.Name -ne 'conhost.exe' })) { $ids.Add([int]$c.ProcessId) }
}
foreach ($id in $ids) {
    $h = [Native.Proc]::OpenProcess(0x0800, $false, $id)   # PROCESS_SUSPEND_RESUME
    if ($h -eq [IntPtr]::Zero) { Write-Output "cannot open $id"; continue }
    $r = if ($Action -eq 'suspend') { [Native.Proc]::NtSuspendProcess($h) } else { [Native.Proc]::NtResumeProcess($h) }
    [void][Native.Proc]::CloseHandle($h)
    $name = ($all | Where-Object { $_.ProcessId -eq $id }).Name
    Write-Output "$Action $id ($name): status $r"
}
Add-Content (Join-Path $Root 'logs\review_queue.log') ("{0}  === queue {1}ed by hand (pids {2})" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Action, ($ids -join ', '))
