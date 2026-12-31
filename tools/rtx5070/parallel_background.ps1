# Sample only the relevant system activity. Never close or pause any job.
param([Parameter(Mandatory=$true)][int]$Samples)
$ErrorActionPreference = "Stop"
$folder = "C:\isaacsim"
$outFile = "runs\rtx5070\parallel\background.jsonl"
for ($i = 0; $i -lt $Samples; $i++) {
    $procs = Get-CimInstance -ClassName Win32_PerfFormattedData_PerfProc_Process | Where-Object { $_.Name -match '^(setup|cuda_13\.5|msiexec|explorer|7z|WinRAR)' }
    $tasks = @($procs | ForEach-Object {
        [ordered]@{ name = $_.Name; pid = $_.IDProcess; cpu = $_.PercentProcessorTime; read_Bps = $_.IOReadBytesPersec; write_Bps = $_.IOWriteBytesPersec }
    })
    $top = @(Get-ChildItem -LiteralPath $folder -Force)
    $count = if ($top.Count -gt 0) { [System.Linq.Enumerable]::Count([System.IO.Directory]::EnumerateFiles($folder, "*", [System.IO.SearchOption]::AllDirectories)) } else { 0 }
    $gpu = & nvidia-smi --query-gpu=driver_version,utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits
    $report = [ordered]@{time = (Get-Date -Format o); tasks = $tasks; isaacsim_files = $count; top_entries = $top.Count; gpu = $gpu}
    $record = $report | ConvertTo-Json -Depth 4 -Compress
    Add-Content -LiteralPath $outFile -Value $record -Encoding utf8
    Write-Output "$($report.time)  $count files  $gpu"
    if ($count -ge 163917) {break}
    if ($i -lt $Samples - 1) { Start-Sleep -Seconds 58 }
}
