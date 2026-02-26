param(
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$Args
)

$ErrorActionPreference = "Stop"

if ($env:PYTHONPATH) {
  $env:PYTHONPATH = "$PSScriptRoot;$($env:PYTHONPATH)"
} else {
  $env:PYTHONPATH = $PSScriptRoot
}

$venvPython = Join-Path $PSScriptRoot ".venv\\Scripts\\python.exe"
if (Test-Path $venvPython) {
  & $venvPython -m cissa_tool.cli @Args
  exit $LASTEXITCODE
}

if (Get-Command py -ErrorAction SilentlyContinue) {
  & py -3 -m cissa_tool.cli @Args
  exit $LASTEXITCODE
}

if (Get-Command python -ErrorAction SilentlyContinue) {
  & python -m cissa_tool.cli @Args
  exit $LASTEXITCODE
}

Write-Error "Python executable not found. Install Python 3 and retry."
exit 1
