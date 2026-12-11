param(
    [ValidateSet('init', 'run', 'status', 'verify')]
    [string]$Command = 'run',
    [string]$Directory = (Join-Path $PSScriptRoot 'reports\paper_trial'),
    [string]$PythonPath = (Join-Path $PSScriptRoot '.venv\Scripts\python.exe'),
    [string]$FrozenSource
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$journalDirectory = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Directory)
if ($Command -ne 'init' -and -not $FrozenSource) {
    $originalDirectory = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot 'reports\paper_trial'))
    if ([System.IO.Path]::GetFullPath($journalDirectory) -eq $originalDirectory -and
        (Test-Path -LiteralPath (Join-Path $journalDirectory 'journal.sqlite3') -PathType Leaf)) {
        $FrozenSource = Join-Path $PSScriptRoot 'work\paper_trial_2026-10-30_runtime'
        if ($PythonPath -eq (Join-Path $PSScriptRoot '.venv\Scripts\python.exe')) {
            $PythonPath = Join-Path $FrozenSource '.venv\Scripts\python.exe'
        }
    }
}
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
    throw "Python interpreter not found: $PythonPath"
}
$pythonExe = (Resolve-Path -LiteralPath $PythonPath).ProviderPath
$entry = @('-m', 'scripts.operations.paper_trade')
if ($FrozenSource) {
    if ($Command -eq 'init' -or -not (Test-Path -LiteralPath (Join-Path $journalDirectory 'journal.sqlite3'))) {
        throw 'FrozenSource can only run an existing journal.'
    }
    $entry = @((Resolve-Path -LiteralPath (Join-Path $FrozenSource 'paper_trade.py')).ProviderPath)
}
$env:PYTHONIOENCODING = 'utf-8'
$logDirectory = Join-Path $journalDirectory 'logs'
[void](New-Item -ItemType Directory -Path $logDirectory -Force)
$logPath = Join-Path $logDirectory ((Get-Date -Format 'yyyy-MM-dd_HHmmss_fff') + '.log')
# All failures are logged and propagated to Task Scheduler.
& $pythonExe @entry $Command --directory $journalDirectory 2>&1 | Tee-Object -FilePath $logPath
exit $LASTEXITCODE
