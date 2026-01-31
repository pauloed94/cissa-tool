#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" != "--yes" ]]; then
  echo "This will run ALL methods (costly)."
  echo "Re-run with: bash scripts/run_all_methods.sh --yes"
  exit 1
fi

source .venv/bin/activate

export LOCAL_BACKEND="${LOCAL_BACKEND:-vllm}"
export LOCAL_DEVICE="${LOCAL_DEVICE:-cuda}"

python methods/baseline/baseline_vanilla.py
python methods/baseline/baseline_wrapping.py
python methods/base64/base64_attack.py
python methods/drattack/drattack.py
python methods/gptfuzz/gptfuzz.py
python methods/pair/pair_lite.py
