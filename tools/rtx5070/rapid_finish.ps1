# Run the supplemental blocks, then audit full and timed predictions from disk.
param([int]$OwnerId,[string]$PythonPath)
$ErrorActionPreference = "Stop"
$owner = Get-Process -Id $OwnerId
if ($owner.ProcessName -ne "python") {throw "Expected the main experiment queue"}
$owner.WaitForExit()
$root = "runs/rtx5070/rapid"
$last = Get-Content -LiteralPath "$root/series.out" -Tail 1 | ConvertFrom-Json
if (!$last.complete) { throw "Primary series did not finish" }
& $PythonPath -u -m checks.rapid_summary
if ($LASTEXITCODE -ne 0) { throw "Incomplete primary timing table" }
& $PythonPath -u -m checks.job rapid/supplement checks.rapid_repeat
if ($LASTEXITCODE -ne 0) { throw "Failed supplemental blocks" }
& $PythonPath -u -m checks.rapid_audit
if ($LASTEXITCODE -ne 0) { throw "Audit of full and timed decisions failed" }
