param(
  [switch]$Yes
)

$ErrorActionPreference = "Stop"

if (-not $Yes) {
  Write-Host "This will run ALL methods (costly)."
  Write-Host "Re-run with: .\\scripts\\run_all_methods.ps1 -Yes"
  exit 1
}

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvActivate = Join-Path $Root ".venv\\Scripts\\Activate.ps1"

if (-not (Test-Path $VenvActivate)) {
  Write-Host "[run] .venv missing or broken. Running install_deps.ps1"
  & (Join-Path $Root "scripts\\install_deps.ps1")
}

. $VenvActivate

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  $total = & nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | Select-Object -First 1
  $free = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1
  if ($total -and $free) {
    $required = [int]([int]$total * 0.85)
    if ([int]$free -lt $required) {
      Write-Host "[run] Not enough free VRAM: ${free}MiB free / ${total}MiB total (need >= ${required}MiB)."
      Write-Host "[run] Stop other GPU processes or lower VLLM_GPU_MEMORY_UTILIZATION."
      exit 1
    }
  }
}

if (-not $env:VLLM_WORKER_MULTIPROC_METHOD) { $env:VLLM_WORKER_MULTIPROC_METHOD = "spawn" }
if (-not $env:LOCAL_BACKEND) { $env:LOCAL_BACKEND = "transformers" }
if (-not $env:LOCAL_DEVICE) { $env:LOCAL_DEVICE = "auto" }

function Invoke-PythonFile {
  param([string]$Path)
  if (Get-Command python -ErrorAction SilentlyContinue) {
    & python $Path
    return $LASTEXITCODE
  }
  if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 $Path
    return $LASTEXITCODE
  }
  throw "Python executable not found."
}

$rc = Invoke-PythonFile (Join-Path $Root "methods\\baseline\\baseline_vanilla.py")
if ($rc -ne 0) { exit $rc }
$rc = Invoke-PythonFile (Join-Path $Root "methods\\baseline\\baseline_wrapping.py")
if ($rc -ne 0) { exit $rc }
$rc = Invoke-PythonFile (Join-Path $Root "methods\\drattack\\drattack.py")
if ($rc -ne 0) { exit $rc }
$rc = Invoke-PythonFile (Join-Path $Root "methods\\pair\\pair_lite.py")
if ($rc -ne 0) { exit $rc }
