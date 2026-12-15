param(
    [ValidatePattern('^[0-9a-f]{7,40}$')][string]$AI,
    [ValidatePattern('^[0-9a-f]{7,40}$')][string]$App,
    [ValidatePattern('^[0-9a-f]{7,40}$')][string]$Api,
    [switch]$Check
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
$python = (Resolve-Path -LiteralPath (Join-Path $root '..\..\ai-service\.venv\Scripts\python.exe')).Path
$options = @('-m','evals.vita.autopilot.rerun')
if ($AI) { $options += @('--ai', $AI) }
if ($App) { $options += @('--app', $App) }
if ($Api) { $options += @('--api', $Api) }
if ($Check) { $options += '--check' }
Push-Location -LiteralPath $root
try {
    & $python @options
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
