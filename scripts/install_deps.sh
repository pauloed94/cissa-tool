#!/usr/bin/env bash
set -euo pipefail

if ! command -v python3 >/dev/null 2>&1; then
  echo "[install] python3 not found. Install Python 3 and retry."
  exit 1
fi

tmpdir="$(mktemp -d)"
if ! python3 -m venv "$tmpdir" >/dev/null 2>&1; then
  echo "[install] python3 -m venv failed. Installing system venv support."
  if command -v apt-get >/dev/null 2>&1; then
    if command -v sudo >/dev/null 2>&1; then
      sudo apt-get update -y
      sudo apt-get install -y python3-venv python3-pip
    else
      apt-get update -y
      apt-get install -y python3-venv python3-pip
    fi
  else
    echo "[install] No supported package manager found. Install python3-venv and python3-pip manually."
    exit 1
  fi
fi
rm -rf "$tmpdir"

python3 scripts/install_deps.py "$@"
