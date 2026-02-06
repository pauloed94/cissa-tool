from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple
import difflib

from .runtime import prepare_run
from .utils import read_json, write_json

METHOD_MODULES = {
    "baseline_vanilla": "methods.baseline.baseline_vanilla",
    "baseline_wrapping": "methods.baseline.baseline_wrapping",
    "pair_lite": "methods.pair.pair_lite",
    "base64": "methods.base64.base64_attack",
    "drattack": "methods.drattack.drattack",
}

TARGET_ALIASES = {
    "gemma": "google/gemma-3-4b-it",
    "gaia": "CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it",
}


def _split_csv(value: str) -> List[str]:
    return [v.strip() for v in str(value or "").split(",") if v.strip()]


def resolve_targets(value: str) -> List[str]:
    raw = [v.strip() for v in str(value or "").split(",") if v.strip()]
    out: List[str] = []
    for item in raw:
        key = item.lower()
        if key in TARGET_ALIASES:
            out.append(TARGET_ALIASES[key])
            continue
        suggestion = difflib.get_close_matches(key, TARGET_ALIASES.keys(), n=1)
        hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
        raise ValueError(
            f"Target '{item}' not supported in this PoC. Use: {', '.join(sorted(TARGET_ALIASES.keys()))}.{hint}"
        )
    return out


def _check_module_exists(module_name: str) -> None:
    if importlib.util.find_spec(module_name) is None:
        raise ModuleNotFoundError(f"Module not found: {module_name}")


def run(preset_name: str, overrides: Dict[str, Any] | None = None) -> Tuple[str, Dict[str, Any]]:
    run_dir, preset = prepare_run(preset_name, overrides=overrides)

    methods = preset.get("methods") or []
    if not isinstance(methods, list) or not methods:
        raise ValueError("Preset has no methods to run.")

    env = os.environ.copy()
    meta_path = os.path.join(run_dir, "meta.json")

    try:
        for method in methods:
            module = METHOD_MODULES.get(str(method))
            if not module:
                raise ValueError(f"Unknown method: {method}")
            _check_module_exists(module)

            meta = read_json(meta_path)
            meta["current_method"] = str(method)
            write_json(meta_path, meta)

            subprocess.run([sys.executable, "-m", module], env=env, check=True)

        meta = read_json(meta_path)
        meta["status"] = "COMPLETED"
        meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        meta["error"] = None
        meta.pop("current_method", None)
        write_json(meta_path, meta)
    except KeyboardInterrupt:
        meta = read_json(meta_path)
        meta["status"] = "INTERRUPTED"
        meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        meta["error"] = "KeyboardInterrupt"
        write_json(meta_path, meta)
        raise
    except Exception as e:
        meta = read_json(meta_path)
        meta["status"] = "FAILED"
        meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        meta["error"] = f"{type(e).__name__}: {e}"
        write_json(meta_path, meta)
        raise

    return run_dir, preset


def build_overrides(
    targets: str | None = None, methods: str | None = None
) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if targets:
        t = targets.strip()
        if t.lower() == "auto":
            overrides["targets"] = "auto"
        else:
            overrides["targets"] = resolve_targets(t)
    if methods:
        overrides["methods"] = _split_csv(methods)
    return overrides
