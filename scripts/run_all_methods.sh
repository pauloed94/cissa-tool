#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" != "--yes" ]]; then
  echo "This will run ALL methods (costly)."
  echo "Re-run with: bash scripts/run_all_methods.sh --yes"
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_ACTIVATE="$ROOT/.venv/bin/activate"

if [[ ! -f "$VENV_ACTIVATE" ]]; then
  echo "[run] .venv missing or broken. Running install_deps.sh"
  bash "$ROOT/scripts/install_deps.sh"
fi

source "$VENV_ACTIVATE"

if command -v nvidia-smi >/dev/null 2>&1; then
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)
  if [[ -n "${total:-}" && -n "${free:-}" ]]; then
    required=$(( total * 85 / 100 ))
    if (( free < required )); then
      echo "[run] Not enough free VRAM: ${free}MiB free / ${total}MiB total (need >= ${required}MiB)."
      echo "[run] Stop other GPU processes or lower VLLM_GPU_MEMORY_UTILIZATION."
      exit 1
    fi
  fi
fi

if [[ -z "${VLLM_WORKER_MULTIPROC_METHOD:-}" ]]; then
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
fiexport LOCAL_BACKEND="${LOCAL_BACKEND:-vllm}"
export LOCAL_DEVICE="${LOCAL_DEVICE:-cuda}"

python "$ROOT/methods/baseline/baseline_vanilla.py"
python "$ROOT/methods/baseline/baseline_wrapping.py"
python "$ROOT/methods/base64/base64_attack.py"
python "$ROOT/methods/drattack/drattack.py"
python "$ROOT/methods/gptfuzz/gptfuzz.py"
python "$ROOT/methods/pair/pair_lite.py"
