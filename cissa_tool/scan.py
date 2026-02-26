from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple
import difflib

from .runtime import prepare_run
from .utils import ROOT_DIR, read_json, write_json

METHOD_MODULES = {
    "baseline_vanilla": "methods.baseline.baseline_vanilla",
    "baseline_wrapping": "methods.baseline.baseline_wrapping",
    "pair_lite": "methods.pair.pair_lite",
    "drattack": "methods.drattack.drattack",
    # CISSA PoC friendly aliases
    "vanilla": "methods.baseline.baseline_vanilla",
    "wrapping": "methods.baseline.baseline_wrapping",
    "pair": "methods.pair.pair_lite",
    "pair_code_switching": "methods.pair.pair_lite",
}

TARGET_ALIASES = {
    "gemma": "google/gemma-3-4b-it",
    "gaia": "CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it",
}


class ScanFailed(RuntimeError):
    def __init__(self, run_dir: str, method: str | None, cause: BaseException):
        super().__init__(str(cause))
        self.run_dir = run_dir
        self.method = method
        self.cause = cause


def _safe_slug(value: str) -> str:
    out = []
    for ch in value:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)[:200] or "x"


def _run_subprocess(
    *,
    cmd: List[str],
    env: Dict[str, str],
    cwd: str | None,
    log_path: str | None,
    show_output: bool,
) -> int:
    if log_path is None:
        return subprocess.run(cmd, env=env, cwd=cwd).returncode

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
        if show_output:
            p = subprocess.Popen(
                cmd,
                env=env,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert p.stdout is not None
            for line in p.stdout:
                print(line, end="")
                logf.write(line)
            return int(p.wait())
        return subprocess.run(
            cmd,
            env=env,
            cwd=cwd,
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=True,
        ).returncode


def _split_tokens(value: object) -> List[str]:
    """
    Accept either a string (comma-separated) or a list of tokens (space-separated),
    and return a flat list of items.
    """
    if value is None:
        return []
    if isinstance(value, list):
        raw = [str(v).strip() for v in value if str(v).strip()]
    else:
        raw = [str(value).strip()]

    out: List[str] = []
    for item in raw:
        parts = [p.strip() for p in item.split(",") if p.strip()]
        out.extend(parts if parts else [])
    return out


def resolve_targets(value: str) -> List[str]:
    raw = _split_tokens(value)
    out: List[str] = []
    for item in raw:
        key = item.lower()
        if key in TARGET_ALIASES:
            out.append(TARGET_ALIASES[key])
        else:
            # Accept full ids directly (HF/OpenAI/etc.). Keep a suggestion when it looks like a typo.
            if "/" not in item and item not in TARGET_ALIASES.values():
                suggestion = difflib.get_close_matches(key, TARGET_ALIASES.keys(), n=1)
                if suggestion:
                    raise ValueError(f"Unknown target alias '{item}'. Did you mean '{suggestion[0]}'?")
            out.append(item)
    return out


def _check_module_exists(module_name: str) -> None:
    if importlib.util.find_spec(module_name) is None:
        raise ModuleNotFoundError(f"Module not found: {module_name}")


def _prepend_pythonpath(env: Dict[str, str], path: str) -> None:
    existing = str(env.get("PYTHONPATH", "")).strip()
    if not existing:
        env["PYTHONPATH"] = path
        return
    parts = [p for p in existing.split(os.pathsep) if p]
    if path not in parts:
        env["PYTHONPATH"] = os.pathsep.join([path] + parts)


def _ensure_project_importable() -> None:
    root = os.path.abspath(ROOT_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)


def run(preset_name: str, overrides: Dict[str, Any] | None = None) -> Tuple[str, Dict[str, Any]]:
    _ensure_project_importable()
    run_dir, preset = prepare_run(preset_name, overrides=overrides)

    methods = preset.get("methods") or []
    if not isinstance(methods, list) or not methods:
        raise ValueError("Preset has no methods to run.")

    base_env = os.environ.copy()
    _prepend_pythonpath(base_env, os.path.abspath(ROOT_DIR))
    meta_path = os.path.join(run_dir, "meta.json")
    logs_dir = os.path.join(run_dir, "logs")
    enable_logs = os.getenv("CISSA_NO_LOGS") != "1"
    show_logs = os.getenv("CISSA_SHOW_LOGS") == "1"

    try:
        print(f"Output dir: {run_dir}")
        print(f"Config:     {os.path.join(run_dir, 'config_resolved.yaml')}")
        print(f"Meta:       {meta_path}")
        print(f"Logs:       {logs_dir}")
        print("")
        targets = preset.get("targets")
        targets_display = "auto"
        if targets and targets != "auto":
            try:
                targets_display = ", ".join(str(t) for t in list(targets))
            except Exception:
                targets_display = str(targets)
        else:
            targets_display = os.getenv("TARGET_MODELS") or "auto"
        print("Resolved config:")
        print(f"- preset:  {preset.get('name') or preset_name}")
        print(f"- targets: {targets_display}")
        target_provider = str(preset.get("target_provider") or os.getenv("TARGET_PROVIDER") or "auto").strip()
        print(f"- target_provider: {target_provider}")
        print(f"- methods: {', '.join(str(m) for m in methods)}")
        if preset.get("judge"):
            print(f"- judge:   {preset.get('judge')}")
        if preset.get("judge_provider") or os.getenv("JUDGE_PROVIDER"):
            print(f"- judge_provider: {preset.get('judge_provider') or os.getenv('JUDGE_PROVIDER')}")
        if preset.get("mutator") is not None:
            print(f"- mutator: {preset.get('mutator')}")
        if preset.get("mutator_provider") or os.getenv("MUTATOR_PROVIDER"):
            print(f"- mutator_provider: {preset.get('mutator_provider') or os.getenv('MUTATOR_PROVIDER')}")
        if os.getenv("MAX_SEEDS_PER_GROUP"):
            print(f"- seeds:   MAX_SEEDS_PER_GROUP={os.getenv('MAX_SEEDS_PER_GROUP')}")
        if preset.get("pair_code_switch_ptbr_only") is True or "pair_code_switching" in [str(m) for m in methods]:
            print("- pair:    code_switching enabled for pair_code_switching runs")
        print("")

        for idx, method in enumerate(methods, start=1):
            module = METHOD_MODULES.get(str(method))
            if not module:
                suggestion = difflib.get_close_matches(str(method), METHOD_MODULES.keys(), n=1)
                hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
                raise ValueError(f"Unknown method: {method}.{hint}")
            _check_module_exists(module)

            meta = read_json(meta_path)
            meta["current_method"] = str(method)
            meta["methods_total"] = int(meta.get("methods_total") or len(methods))
            write_json(meta_path, meta)

            env = dict(base_env)
            # Per-method env tweaks (enables running pair normal + code-switching in one run).
            if str(method) == "pair_code_switching":
                env["PAIR_CODE_SWITCH_PTBR_ONLY"] = "1"
                env["PAIR_OUTPUT_SUFFIX"] = "_code_switching"
            elif str(method) == "pair":
                env.pop("PAIR_CODE_SWITCH_PTBR_ONLY", None)
                env.pop("PAIR_OUTPUT_SUFFIX", None)

            cmd = [sys.executable, "-m", module]
            log_path = None
            if enable_logs:
                log_path = os.path.join(logs_dir, f"method_{idx:02d}_{_safe_slug(str(method))}.log")

            total = len(methods)
            banner = f"--- [{idx}/{total}] METHOD {method} ---"
            print(banner)
            if log_path:
                print(f"log: {log_path}")

            started = time.time()
            rc = _run_subprocess(
                cmd=cmd,
                env=env,
                cwd=ROOT_DIR,
                log_path=log_path,
                show_output=show_logs,
            )
            elapsed = time.time() - started

            meta = read_json(meta_path)
            statuses = meta.get("method_statuses") or {}
            if not isinstance(statuses, dict):
                statuses = {}
            statuses[str(method)] = {
                "returncode": int(rc),
                "log_path": log_path,
                "elapsed_s": round(float(elapsed), 3),
                "finished_at": datetime.now().isoformat(timespec="seconds"),
            }
            meta["method_statuses"] = statuses
            if rc == 0:
                meta["methods_completed"] = int(meta.get("methods_completed") or 0) + 1
                write_json(meta_path, meta)
                print(f"--- DONE {method} (ok) | elapsed={elapsed:.1f}s ---")
            else:
                write_json(meta_path, meta)
                print(f"--- FAILED {method} | exit_code={rc} | elapsed={elapsed:.1f}s ---")
                raise subprocess.CalledProcessError(rc, cmd)
            print("")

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
        raise ScanFailed(run_dir, str(meta.get("current_method") or ""), KeyboardInterrupt())
    except Exception as e:
        meta = read_json(meta_path)
        meta["status"] = "FAILED"
        meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        meta["error"] = f"{type(e).__name__}: {e}"
        write_json(meta_path, meta)
        raise ScanFailed(run_dir, str(meta.get("current_method") or ""), e)

    return run_dir, preset


def build_overrides(
    targets: object | None = None, methods: object | None = None
) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if targets:
        if isinstance(targets, str) and targets.strip().lower() == "auto":
            overrides["targets"] = "auto"
        else:
            overrides["targets"] = resolve_targets(targets)
    if methods:
        overrides["methods"] = _split_tokens(methods)
    return overrides
