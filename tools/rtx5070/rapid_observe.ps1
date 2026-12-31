# Supplement per-trial WDDM counters with process names for visible 3D activity.
param([int]$OwnerId)
$ErrorActionPreference = "Stop"
$owner = Get-Process -Id $OwnerId
if ($owner.ProcessName -ne "python") {throw "Expected Python experiment owner"}
$root = Join-Path $PWD 'runs/rtx5070/rapid'
$desktop = [IO.StreamWriter]::new([IO.File]::Open((Join-Path $root "desktop_$OwnerId.csv"),[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read))
$active = [IO.StreamWriter]::new([IO.File]::Open((Join-Path $root "process_$OwnerId.csv"),[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read))
$invariant = [Globalization.CultureInfo]::InvariantCulture
try {
    $desktop.WriteLine('unix_ms,vvp_count,vvp_cpu_s,fusion_count,fusion_3d_pct,other_3d_pct,invalid')
    $active.WriteLine('unix_ms,pid,process,engine_3d_pct')
    while (!$owner.HasExited) {
        $tasks = @(Get-Process)
        $byId = @{}
        foreach ($task in $tasks) { $byId[$task.Id] = $task.ProcessName }
        $sim = @($tasks | Where-Object { $_.ProcessName -eq 'vvp' })
        $total = ($sim | Measure-Object -Property CPU -Sum).Sum
        $cad = @($tasks | Where-Object { $_.ProcessName -eq 'Fusion360' })
        $counter = Get-Counter -Counter '\GPU Engine(*eng_0_engtype_3D)\Utilization Percentage' -ErrorAction Continue
        $epoch = [DateTimeOffset]::Now.ToUnixTimeMilliseconds()
        $fusion = 0.0
        $other = 0.0
        $invalid = 0
        foreach ($c in $counter.CounterSamples) {
            if ($c.Status -gt 1 -or $c.CookedValue -lt 0 -or $c.CookedValue -gt 100) { $invalid += 1 }
            elseif ($c.InstanceName -match '^pid_(\d+)_') {
                $idNumber = [int]$Matches[1]
                $name = [string]$byId[$idNumber]
                if ($name -eq "Fusion360") { $fusion += $c.CookedValue }
                if ($name -ne 'python') { $other += $c.CookedValue }
                if ($c.CookedValue -gt 0.05) {
                    $active.WriteLine([string]::Format($invariant,'{0},{1},"{2}",{3:F4}',$epoch,$idNumber,$name.Replace('"','""'),$c.CookedValue))
                }
            }
        }
        $desktop.WriteLine([string]::Format($invariant,'{0},{1},{2:F1},{3},{4:F4},{5:F4},{6}',
            $epoch,$sim.Count,[double]$total,$cad.Count,$fusion,$other,$invalid))
        $desktop.Flush()
        $active.Flush()
        Start-Sleep -Seconds 9
    }
} finally {
    $desktop.Dispose()
    $active.Dispose()
}
