# Launch training-only CUDA gates after all fit workers release the RTX 5070.
param([int]$OwnerId, [string]$PythonPath)
$ErrorActionPreference = "Stop"
$owner = Get-Process -Id $OwnerId
if ($owner.ProcessName -ne "python") { throw "Expected the training queue process" }
$owner.WaitForExit()
$root = "runs/rtx5070/rapid"
$final = Get-Content -LiteralPath "$root/training.out" -Tail 1 | ConvertFrom-Json
if ($final.fits_complete -ne 15) { throw "Training was incomplete" }
foreach ($case in @("ucf101","hmdb51_1","ssv2")) {
    & $PythonPath -u -m checks.job "rapid/gate_$case" checks.rapid_gate $case
    if ($LASTEXITCODE -ne 0) { throw "Training-only verification failed at $case" }
}
