from __future__ import annotations

import csv
import os
import json
from datetime import datetime
from typing import Any, Dict, List

from .domain.naming import RESULT_DIR_PREFIX, is_result_dir_name, normalize_result_ref
from .infrastructure.clock_id import generate_result_id

try:
    import yaml
except Exception:  # pragma: no cover - optional at runtime
    yaml = None  # type: ignore

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PRESETS_DIR = os.path.join(os.path.dirname(__file__), "presets")
CUSTOM_PRESETS_DIR = os.path.join(ROOT_DIR, "presets")


def _require_yaml() -> None:
    if yaml is None:
        raise RuntimeError("PyYAML not installed. Install it with: pip install pyyaml")


def list_preset_files() -> List[str]:
    builtin: Dict[str, str] = {}
    if os.path.isdir(PRESETS_DIR):
        for name in os.listdir(PRESETS_DIR):
            if not name.lower().endswith((".yml", ".yaml")):
                continue
            key = os.path.splitext(name)[0]
            builtin[key] = os.path.join(PRESETS_DIR, name)
    custom: Dict[str, str] = {}
    if os.path.isdir(CUSTOM_PRESETS_DIR):
        for name in os.listdir(CUSTOM_PRESETS_DIR):
            if not name.lower().endswith((".yml", ".yaml")):
                continue
            key = os.path.splitext(name)[0]
            custom[key] = os.path.join(CUSTOM_PRESETS_DIR, name)
    duplicates = sorted(set(builtin.keys()) & set(custom.keys()))
    if duplicates:
        names = ", ".join(duplicates)
        raise ValueError(
            f"Preset name conflict between built-in and custom presets: {names}. "
            "Preset names must be globally unique."
        )
    candidates = dict(builtin)
    candidates.update(custom)
    return [candidates[name] for name in sorted(candidates.keys())]


def list_result_dirs(results_root: str | None = None) -> List[str]:
    if results_root is None:
        results_root = os.path.join(ROOT_DIR, "results")
    if not os.path.isdir(results_root):
        return []
    out = []
    for name in os.listdir(results_root):
        if is_result_dir_name(name):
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


def generate_result_dir_name() -> str:
    return f"{RESULT_DIR_PREFIX}{generate_result_id()}"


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


def get_latest_result_dir(results_root: str | None = None) -> str:
    if results_root is None:
        results_root = os.path.join(ROOT_DIR, "results")
    if not os.path.isdir(results_root):
        raise FileNotFoundError(f"Results directory not found: {results_root}")

    results = list_result_dirs(results_root)
    if not results:
        raise FileNotFoundError(f"No result directories found in: {results_root}")
    return results[0]


def resolve_result_dir(result_ref: str, results_root: str | None = None) -> str:
    if results_root is None:
        results_root = os.path.join(ROOT_DIR, "results")
    if os.path.isdir(result_ref):
        return result_ref
    name = normalize_result_ref(result_ref)
    if not name:
        raise FileNotFoundError("Result reference is empty.")
    candidate = os.path.join(results_root, name)
    if os.path.isdir(candidate):
        return candidate
    raise FileNotFoundError(f"Result directory not found: {result_ref}")


# Backward-compatible internal aliases.
def list_run_dirs(results_root: str | None = None) -> List[str]:
    return list_result_dirs(results_root)


def get_latest_run_dir(results_root: str | None = None) -> str:
    return get_latest_result_dir(results_root)


def resolve_run_dir(run_ref: str, results_root: str | None = None) -> str:
    return resolve_result_dir(run_ref, results_root)


def generate_run_id() -> str:
    # Old helper kept only for internals not yet migrated.
    return datetime.now().strftime("%Y%m%d_%H%M%S")
