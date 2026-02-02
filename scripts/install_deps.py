#!/usr/bin/env python3
import argparse
import os
import platform
import subprocess
import sys
import venv
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _run(cmd, *, env=None, check=True):
    if check:
        subprocess.check_call(cmd, env=env)
        return True
    return subprocess.run(cmd, env=env, check=False).returncode == 0


def _venv_healthy(venv_python: Path) -> bool:
    if not venv_python.exists():
        return False
    return _run([str(venv_python), "-m", "pip", "--version"], check=False)


def _ensure_pip(venv_python: Path) -> None:
    if _run([str(venv_python), "-m", "pip", "--version"], check=False):
        return
    print("[install] pip missing inside venv, running ensurepip")
    _run([str(venv_python), "-m", "ensurepip", "--upgrade"])
    if not _run([str(venv_python), "-m", "pip", "--version"], check=False):
        raise SystemExit("[install] pip still missing in venv. Recreate venv or install pip manually.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Install project dependencies into .venv")
    parser.add_argument("--venv", default=str(ROOT / ".venv"), help="Path to virtualenv (default: .venv)")
    parser.add_argument(
        "--with-vllm",
        action="store_true",
        help="Attempt to install vLLM (may be unsupported on some platforms)",
    )
    parser.add_argument(
        "--no-vllm",
        action="store_true",
        help="Skip vLLM installation (even on Linux)",
    )
    args = parser.parse_args()

    venv_dir = Path(args.venv).resolve()
    venv_python = _venv_python(venv_dir)

    if venv_dir.exists() and not _venv_healthy(venv_python):
        print(f"[install] Existing venv looks broken. Recreating: {venv_dir}")
        shutil.rmtree(venv_dir)

    if not venv_dir.exists():
        print(f"[install] Creating virtualenv at {venv_dir}")
        try:
            venv.EnvBuilder(with_pip=True).create(venv_dir)
        except Exception as exc:
            print("[install] Failed to create venv. You may be missing system venv support.")
            if os.name != "nt":
                print("[install] On Debian/Ubuntu: install python3-venv and python3-pip, then retry.")
            raise SystemExit(1) from exc
    else:
        print(f"[install] Using existing virtualenv at {venv_dir}")

    _ensure_pip(venv_python)

    print("[install] Upgrading pip/setuptools/wheel")
    _run([str(venv_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])

    print("[install] Installing requirements.txt")
    _run([str(venv_python), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])

    want_vllm = args.with_vllm
    if not args.no_vllm and not args.with_vllm:
        want_vllm = platform.system().lower() == "linux"

    if want_vllm:
        try:
            print("[install] Installing vLLM (may be platform-specific)")
            _run([str(venv_python), "-m", "pip", "install", "vllm"])
        except subprocess.CalledProcessError:
            print("[install] vLLM install failed. You can install it manually if needed.")

    print("[install] Done.")
    print("[install] Next steps:")
    print("  - Activate .venv")
    if os.name == "nt":
        print(r"    .\.venv\Scripts\Activate.ps1")
    else:
        print("    source .venv/bin/activate")
    print("  - Run a method script or a direct python entrypoint")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
