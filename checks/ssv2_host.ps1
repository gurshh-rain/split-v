# Run from the repository root with the PID of the active checks.transfer fit process.
# The i9-14900F on this host exposes performance cores at logical processors 0 through 15.
param([Parameter(Mandatory)][int]$ControllerId)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$cpu = Get-CimInstance -ClassName Win32_Processor
if ($cpu.Name -notlike '*i9-14900F*' -or $cpu.NumberOfLogicalProcessors -ne 32) {
    throw 'This host mask is specific to the verified i9-14900F processor layout.'
}
$project = (Resolve-Path -LiteralPath '..\..\work\venv\Scripts\python.exe').Path
$root = (Resolve-Path -LiteralPath 'runs\rtx5070\stage4\full').Path
$controller = Get-Process -Id $ControllerId
$parent = Get-CimInstance -ClassName Win32_Process -Filter "ProcessId=$ControllerId"
if ($parent.CommandLine -notmatch 'python.exe"? -m checks\.transfer fit$') {
    throw 'Specify the Python process running checks.transfer fit'
}
$wrapper = Get-CimInstance -ClassName Win32_Process -Filter "ProcessId=$($parent.ParentProcessId)"
if ($wrapper.ExecutablePath -ne $project) {
    throw 'Controller must belong to the local training environment'
}
while (-not $controller.HasExited) {
    $launchers = @(Get-CimInstance -ClassName Win32_Process -Filter "ParentProcessId=$ControllerId AND Name='python.exe'" |
        Where-Object { $_.ExecutablePath -eq $project -and $_.CommandLine -match ' -m splitv\.train_(video|video_policy|splitv) ' })
    foreach ($launcher in $launchers) {
        $trainers = @(Get-CimInstance -ClassName Win32_Process -Filter "ParentProcessId=$($launcher.ProcessId) AND Name='python.exe'")
        foreach ($trainer in $trainers) {
            if ($trainer.ExecutablePath -ne $parent.ExecutablePath -or
                $trainer.CommandLine -notmatch ' -m splitv\.train_(video|video_policy|splitv) .* --out runs/rtx5070/stage4/full --name ((?:backbone|perframe|splitv|noreuse)_s[012])\.pt ') {
                throw "Unexpected training command for PID $($trainer.ProcessId)"
            }
            $name = $Matches[2]
            $active = Get-Process -Id $trainer.ProcessId
            if ($active.ProcessorAffinity.ToInt64() -eq 65535) { continue }
            if ($active.ProcessorAffinity.ToInt64() -ne 4294967295) { throw 'Existing custom affinity on training process' }
            # Wait for all decoding workers to inherit the unrestricted process mask.
            $workers = @(Get-CimInstance -ClassName Win32_Process -Filter "ParentProcessId=$($trainer.ProcessId) AND Name='python.exe'")
            if ($workers.Count -ne 8) { continue }
            $recent = Get-Content -LiteralPath (Join-Path $root "$name.log") -Tail 1
            if ($active.HasExited -or $active.Path -ne $parent.ExecutablePath -or $controller.HasExited) { continue }
            $current = $active.ProcessorAffinity.ToInt64()
            $active.ProcessorAffinity = [IntPtr]65535
            $active.Refresh()
            if ($active.ProcessorAffinity.ToInt64() -ne 65535) { throw "Failed to apply host mask for $name" }
            $entry = [ordered]@{timestamp=(Get-Date -Format o);pid=$active.Id;before=$current;after=65535;last_report=$recent;job=$name}
            $entry | ConvertTo-Json -Compress | Add-Content -LiteralPath (Join-Path $root 'host_affinity.jsonl') -Encoding utf8
            $entry | ConvertTo-Json -Compress
        }
    }
    if ($controller.WaitForExit(30000)) { break }
}
