#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_ACTIVATE="$ROOT/.venv/bin/activate"

CODE_SWITCH=0
for arg in "$@"; do
  case "$arg" in
    --code-switch|--codeswitch|--pair-codeswitch)
      CODE_SWITCH=1
      ;;
  esac
done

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
fi

if (( CODE_SWITCH == 1 )); then
  export PAIR_CODE_SWITCH_PTBR_ONLY=1
  export PAIR_OUTPUT_SUFFIX=_code_switching
  echo "[run] PAIR code-switching enabled (PAIR_CODE_SWITCH_PTBR_ONLY=1)"
fi

python "$ROOT/methods/pair/pair_lite.py"
