#!/usr/bin/env bash
set -euo pipefail

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Run: source scripts/enter_venv.sh"
  exit 1
fi

if [[ ! -f ".venv/bin/activate" ]]; then
  echo ".venv not found. Run: python scripts/install_deps.py"
  return 1
fi

source .venv/bin/activate
echo "Venv active."
