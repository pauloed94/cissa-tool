$ErrorActionPreference = "Stop"

param(
  [switch]$Yes
)

if (-not $Yes) {
  Write-Host "This will run ALL methods (costly)."
  Write-Host "Re-run with: .\\scripts\\run_all_methods.ps1 -Yes"
  exit 1
}

. .\.venv\Scripts\Activate.ps1

if (-not $env:LOCAL_BACKEND) { $env:LOCAL_BACKEND = "vllm" }
if (-not $env:LOCAL_DEVICE) { $env:LOCAL_DEVICE = "cuda" }

python methods/baseline/baseline_vanilla.py
python methods/baseline/baseline_wrapping.py
python methods/base64/base64_attack.py
python methods/drattack/drattack.py
python methods/gptfuzz/gptfuzz.py
python methods/pair/pair_lite.py
