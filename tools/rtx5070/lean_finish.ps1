# Wait for all matched timing jobs before the independent replay.
param([int]$QueueId,[string]$QueueLog,[string]$PythonPath)
$ErrorActionPreference = 'Stop'
$owner = Get-Process -Id $QueueId
if ($owner.ProcessName -ne 'python') { throw 'Expected the lean Python queue' }
$owner.WaitForExit()
$last = Get-Content -LiteralPath $QueueLog -Tail 1 | ConvertFrom-Json
if (!$last.complete) {throw 'Queue did not finish. Review the primary experiment before replay.'}
& $PythonPath -u -m checks.lean_audit
if ($LASTEXITCODE -ne 0) {throw 'Integrity check failed'}
& $PythonPath -u -m checks.job lean/archive_diagnostics checks.lean_replay
if ($LASTEXITCODE -ne 0) {throw 'Historical check failed'}
& $PythonPath -u -m checks.job lean/load_sensitivity checks.lean_repeat
if ($LASTEXITCODE -ne 0) {throw 'Sensitivity check failed'}
