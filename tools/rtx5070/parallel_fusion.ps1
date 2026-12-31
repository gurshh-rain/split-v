# Observe an existing process; do not change the application's state.
param([int]$BenchmarkProcess,[int]$FusionProcess)
$ErrorActionPreference = "Stop"
$app = Get-Process -Id $FusionProcess
$ownerProcess = Get-Process -Id $BenchmarkProcess
if ($app.ProcessName -ne 'Fusion360' -or $ownerProcess.ProcessName -ne 'python') { throw "Unexpected process" }
$path = "runs\rtx5070\parallel\fusion.csv"
$stream = [System.IO.File]::CreateText([IO.Path]::GetFullPath($path))
$culture = [System.Globalization.CultureInfo]::InvariantCulture
try {
    $stream.WriteLine("unix_ms,process_id,start_ms,engine3d_pct,max_other_engine_pct,wddm_dedicated_bytes,invalid")
    $paths = @("\GPU Engine(pid_$($FusionProcess)_*)\Utilization Percentage",
               "\GPU Process Memory(pid_$($FusionProcess)_*)\Dedicated Usage")
    Get-Counter -Counter $paths -Continuous -SampleInterval 1 -ErrorAction Continue | ForEach-Object {
        $engine = -1.0
        $other = 0.0
        $memory = -1.0
        $failed = 0
        foreach ($sample in $_.CounterSamples) {
            if ($sample.Status -gt 1 -or $sample.CookedValue -lt 0) { $failed += 1 }
            elseif ($sample.Path.EndsWith('\dedicated usage')) {$memory = $sample.CookedValue}
            elseif ($sample.InstanceName.EndsWith('eng_0_engtype_3d')) {$engine = $sample.CookedValue}
            else { $other = [math]::Max($other, $sample.CookedValue) }
        }
        $stamp = [DateTimeOffset]$_.Timestamp
        $start = [DateTimeOffset]$app.StartTime
        $stream.WriteLine([string]::Format($culture, "{0},{1},{2},{3:F5},{4:F5},{5:F0},{6}",
            $stamp.ToUnixTimeMilliseconds(),$FusionProcess,$start.ToUnixTimeMilliseconds(),$engine,$other,$memory,$failed))
        $stream.Flush()
        if ($app.HasExited -or $ownerProcess.HasExited) { break }
    }
} finally {
    $stream.Dispose()
}
