$ErrorActionPreference = "Stop"

if ($MyInvocation.InvocationName -ne ".") {
  Write-Host "Run: .\\scripts\\enter_venv.ps1"
  exit 1
}

if (-not (Test-Path ".\\.venv\\Scripts\\Activate.ps1")) {
  Write-Host ".venv not found. Run: python scripts\\install_deps.py"
  exit 1
}

. .\.venv\Scripts\Activate.ps1
Write-Host "Venv active."
