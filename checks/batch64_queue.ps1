param([int]$EvaluationProcess, [string]$PythonPath)
$ErrorActionPreference = "Stop"
$root = "runs/rtx5070/batch64"
$owner = Get-Process -Id $EvaluationProcess
if ($owner.ProcessName -ne "python") {throw "Expected the batch-64 evaluation queue"}
$owner.WaitForExit()
$final = Get-Content -LiteralPath "$root/full.out" -Tail 1 | ConvertFrom-Json
if (!$final.complete -or $final.evaluated -ne 15) {throw "Full batch-64 evaluations did not pass"}
& $PythonPath -u -m checks.batch64_matched
if ($LASTEXITCODE -ne 0) {throw "Check batch-64 timing logs before continuing"}
