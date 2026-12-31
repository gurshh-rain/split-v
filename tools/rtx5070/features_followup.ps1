# Run after all synchronized trials finish. Keep the full high-CPU-load ablation and its metadata.
param([Parameter(Mandatory=$true)][string]$Interpreter)
$ErrorActionPreference = 'Stop'
$folder = (Resolve-Path -LiteralPath 'runs\rtx5070\features').Path
$finished = Get-Content -LiteralPath "$folder\timing.json" -Raw | ConvertFrom-Json
if ($finished.exit_code -ne 0 -or (Get-ChildItem -LiteralPath "$folder\timing" -Filter '*.json' -File).Count -ne 483) {
    throw 'The main timing sweep is incomplete'
}
$files = @('selector_repeats.jsonl','ablation_engine.csv','ablation_engine.csv.stop')
foreach ($name in $files) {
    if ((Test-Path -LiteralPath "$folder\busy_$name") -or !(Test-Path -LiteralPath "$folder\$name")) {
        throw "Review existing files before preserving $name"
    }
}
foreach ($name in $files) {
    $hash = (Get-FileHash -LiteralPath "$folder\$name").Hash
    Rename-Item -LiteralPath "$folder\$name" -NewName "busy_$name"
    if ((Get-FileHash -LiteralPath "$folder\busy_$name").Hash -ne $hash) { throw "Hash mismatch for $name" }
}
$fusion = Get-Process -Name Fusion360 -ErrorAction SilentlyContinue
if ($fusion) {
    $meter = Start-Process -FilePath pwsh -ArgumentList @('-NoProfile','-NonInteractive','-File','..\..\work\features_fusion2.ps1','-BenchmarkProcess',$PID,'-FusionProcess',$fusion.Id) -WorkingDirectory $PWD.Path -WindowStyle Hidden -PassThru
    Write-Output "Observer $($meter.Id)"
}
& $Interpreter -m checks.job features/recheck checks.features_ablation
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
& $Interpreter -m checks.job features/direct checks.features_direct
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
