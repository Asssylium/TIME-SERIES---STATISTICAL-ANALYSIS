param(
    [string]$Directory = (Join-Path $PSScriptRoot 'reports\paper_trial'),
    [string]$TaskName = 'XSMB-Paper-90Day-Trial',
    [string]$PythonPath,
    [string]$FrozenSource
)
$ErrorActionPreference = 'Stop'
$journalDirectory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Directory)
$journalSummary = Join-Path $journalDirectory 'summary.json'
if (-not (Test-Path -LiteralPath $journalSummary)) {
    throw 'Run .\run_paper.ps1 init first.'
}
$trial = Get-Content -LiteralPath $journalSummary -Raw -Encoding UTF8 | ConvertFrom-Json
if ($trial.protocol.start -eq '2026-10-30' -and $trial.protocol.stake -eq 23000 -and $trial.protocol.gross_per_occurrence -eq 80000) {
    if (-not $FrozenSource) {
        $FrozenSource = Join-Path $PSScriptRoot 'work\paper_trial_2026-10-30_runtime'
    }
    if (-not $PythonPath) {
        $PythonPath = Join-Path $FrozenSource '.venv\Scripts\python.exe'
    }
}
if ($FrozenSource -and -not (Test-Path -LiteralPath (Join-Path $FrozenSource 'paper_trade.py') -PathType Leaf)) {
    throw "Frozen paper-trial source not found: $FrozenSource"
}
if ($PythonPath -and -not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
    throw "Paper-trial Python not found: $PythonPath"
}
if ((Get-TimeZone).BaseUtcOffset.TotalHours -ne 7 -or (Get-TimeZone).SupportsDaylightSavingTime) {
    throw 'This schedule requires the Windows timezone to be UTC+07:00 without DST.'
}
$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
$runner = Join-Path $PSScriptRoot 'run_paper.ps1'
$powershellPath = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "' + $runner + '" -Command run -Directory "' + $journalDirectory + '"'
if ($PythonPath) {
    $arguments += ' -PythonPath "' + (Resolve-Path -LiteralPath $PythonPath).ProviderPath + '"'
}
if ($FrozenSource) {
    $arguments += ' -FrozenSource "' + (Resolve-Path -LiteralPath $FrozenSource).ProviderPath + '"'
}
$action = New-ScheduledTaskAction -Execute $powershellPath -Argument $arguments -WorkingDirectory $PSScriptRoot
if ($existing) {
    Set-ScheduledTask -TaskName $taskName -Action $action | Select-Object TaskName, State
    Write-Output 'Existing task action updated; its original triggers and account were preserved.'
    exit 0
}
$startDate = [datetime]::ParseExact($trial.protocol.start, 'yyyy-MM-dd', [System.Globalization.CultureInfo]::InvariantCulture)
$triggers = @(
    (New-ScheduledTaskTrigger -Daily -At ($startDate.AddHours(17))),
    (New-ScheduledTaskTrigger -Daily -At ($startDate.AddHours(19).AddMinutes(30)))
)
foreach ($trigger in $triggers) {
    $trigger.EndBoundary = $trial.protocol.end + 'T23:59:59'
}
$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Principal $principal -Settings $settings -Description 'Paper only: frozen Poisson Top 5 trial. Predict 17:00; settle 19:30 UTC+7. No real wagers.' | Select-Object TaskName, State
Write-Output 'Runs only while this Windows user is logged in and the computer is awake. Late runs never backdate forecasts.'
