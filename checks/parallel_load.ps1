# The desktop GPU's compute work is accounted on WDDM engine 0 (3D).
param(
    [Parameter(Mandatory = $true)][int]$BenchmarkProcess,
    [Parameter(Mandatory = $true)][string]$OutputPath
)
$ErrorActionPreference = "Stop"
$clock = [System.Globalization.CultureInfo]::InvariantCulture
$writer = [System.IO.File]::CreateText($OutputPath)
try {
    $writer.WriteLine("unix_ms,benchmark_pct,other_pct,largest_other_pct,invalid_counters,cpu_pct,disk_bytes_s")
    $paths = @('\GPU Engine(*eng_0_engtype_3D)\Utilization Percentage',
               '\Processor(_Total)\% Processor Time', '\PhysicalDisk(_Total)\Disk Bytes/sec')
    Get-Counter -Counter $paths -Continuous -SampleInterval 1 -ErrorAction Continue |
        ForEach-Object {
            $benchmark = 0.0
            $other = 0.0
            $largest = 0.0
            $invalid = 0
            $cpu = -1.0
            $disk = -1.0
            foreach ($entry in $_.CounterSamples) {
                if ($entry.Status -gt 1 -or $entry.CookedValue -lt 0) {
                    $invalid += 1
                } elseif ($entry.Path.EndsWith('\disk bytes/sec')) {
                    $disk = $entry.CookedValue
                } elseif ($entry.Path.EndsWith('\% processor time')) {
                    $cpu = $entry.CookedValue
                } elseif ($entry.CookedValue -gt 100) {
                    $invalid += 1
                } elseif ($entry.InstanceName -like "pid_$($BenchmarkProcess)_*") {
                    $benchmark += $entry.CookedValue
                } else {
                    $other += $entry.CookedValue
                    $largest = [Math]::Max($largest, $entry.CookedValue)
                }
            }
            $utc = [DateTimeOffset]$_.Timestamp
            $writer.WriteLine([string]::Format($clock, "{0},{1:F4},{2:F4},{3:F4},{4},{5:F4},{6:F1}",
                    $utc.ToUnixTimeMilliseconds(), $benchmark, $other, $largest, $invalid, $cpu, $disk))
            $writer.Flush()
            if (Test-Path -LiteralPath "$OutputPath.stop") { break }
        }
} finally {
    $writer.Dispose()
}
