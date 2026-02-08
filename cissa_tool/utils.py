from __future__ import annotations

import csv
import os
import json
from datetime import datetime
from typing import Any, Dict, List

try:
    import yaml
except Exception:  # pragma: no cover - optional at runtime
    yaml = None  # type: ignore

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PRESETS_DIR = os.path.join(os.path.dirname(__file__), "presets")


def _require_yaml() -> None:
    if yaml is None:
        raise RuntimeError("PyYAML not installed. Install it with: pip install pyyaml")


def list_preset_files() -> List[str]:
    if not os.path.isdir(PRESETS_DIR):
        return []
    out = []
    for name in os.listdir(PRESETS_DIR):
        if name.lower().endswith((".yml", ".yaml")):
            out.append(os.path.join(PRESETS_DIR, name))
    return sorted(out)


def list_run_dirs(results_root: str | None = None) -> List[str]:
    if results_root is None:
        results_root = os.path.join(ROOT_DIR, "results")
    if not os.path.isdir(results_root):
        return []
    out = []
    for name in os.listdir(results_root):
        if name.startswith("run_"):
            path = os.path.join(results_root, name)
            if os.path.isdir(path):
                out.append(path)
    out.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return out


def load_yaml(path: str) -> Dict[str, Any]:
    _require_yaml()
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def save_yaml(path: str, payload: Dict[str, Any]) -> None:
    _require_yaml()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def generate_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [dict(row) for row in reader]


def read_json(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f) or {}
    if isinstance(data, dict):
        return data
    return {}


def write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def get_latest_run_dir(results_root: str | None = None) -> str:
    if results_root is None:
        results_root = os.path.join(ROOT_DIR, "results")
    if not os.path.isdir(results_root):
        raise FileNotFoundError(f"Results directory not found: {results_root}")

    runs = list_run_dirs(results_root)
    if not runs:
        raise FileNotFoundError(f"No run directories found in: {results_root}")
    return runs[0]


def resolve_run_dir(run_ref: str, results_root: str | None = None) -> str:
    if results_root is None:
        results_root = os.path.join(ROOT_DIR, "results")
    if os.path.isdir(run_ref):
        return run_ref
    name = run_ref.strip()
    if not name:
        raise FileNotFoundError("Run reference is empty.")
    if not name.startswith("run_"):
        name = f"run_{name}"
    candidate = os.path.join(results_root, name)
    if os.path.isdir(candidate):
        return candidate
    raise FileNotFoundError(f"Run directory not found: {run_ref}")
