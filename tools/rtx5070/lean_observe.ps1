# Sample simulator and CAD activity only for the lifespan of this experiment.
param([int]$OwnerId)
$ErrorActionPreference = 'Stop'
$owner = Get-Process -Id $OwnerId
if ($owner.ProcessName -ne 'python') {throw "Expected a Python queue process"}
$out = Join-Path $PWD "runs\rtx5070\lean\desktop_$OwnerId.csv"
$stream = [IO.StreamWriter]::new([IO.File]::Open($out, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read))
try {
    $stream.WriteLine('unix_ms,vvp_count,vvp_cpu_s,fusion_count,fusion_3d_pct,other_3d_pct,invalid')
    while (!$owner.HasExited) {
        $tasks = @(Get-Process)
        $sim = @($tasks | Where-Object {$_.ProcessName -eq 'vvp'})
        $cad = @($tasks | Where-Object {$_.ProcessName -eq 'Fusion360'} | Select-Object -ExpandProperty Id)
        $bench = @($tasks | Where-Object {$_.ProcessName -eq 'python'} | Select-Object -ExpandProperty Id)
        $total = ($sim | Measure-Object -Property CPU -Sum).Sum
        $counter = Get-Counter -Counter '\GPU Engine(*eng_0_engtype_3D)\Utilization Percentage' -ErrorAction Continue
        $fusion = 0.0
        $other = 0.0
        $invalid = 0
        foreach ($c in $counter.CounterSamples) {
            if ($c.Status -gt 1 -or $c.CookedValue -lt 0 -or $c.CookedValue -gt 100) {$invalid += 1}
            elseif ($c.InstanceName -match '^pid_(\d+)_') {
                $candidate = [int]$Matches[1]
                if ($cad -contains $candidate) {$fusion += $c.CookedValue}
                if ($bench -notcontains $candidate) {$other += $c.CookedValue}
            }
        }
        $stream.WriteLine([string]::Format([Globalization.CultureInfo]::InvariantCulture,
            "{0},{1},{2:F1},{3},{4:F4},{5:F4},{6}", [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(),
            $sim.Count, [double]$total, $cad.Count, $fusion, $other, $invalid))
        $stream.Flush()
        Start-Sleep -Seconds 14
    }
} finally {
    $stream.Dispose()
}
