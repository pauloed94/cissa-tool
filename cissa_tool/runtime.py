from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, Tuple

from .utils import ROOT_DIR, PRESETS_DIR, generate_run_id, load_yaml, save_yaml, ensure_dir, write_json


def _resolve_preset_name(preset_name: str) -> str:
    base = preset_name.strip()
    if base.lower().endswith((".yml", ".yaml")):
        return base
    return f"{base}.yaml"


def load_preset(preset_name: str) -> Dict[str, Any]:
    filename = _resolve_preset_name(preset_name)
    path = os.path.join(PRESETS_DIR, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Preset not found: {path}")
    return load_yaml(path)


def _apply_overrides(preset: Dict[str, Any], overrides: Dict[str, Any] | None) -> Dict[str, Any]:
    merged = dict(preset)
    if not overrides:
        return merged
    for k, v in overrides.items():
        if v is None:
            continue
        merged[k] = v
    return merged


def resolve_config(
    preset_name: str, overrides: Dict[str, Any] | None = None
) -> Tuple[str, Dict[str, Any]]:
    preset = load_preset(preset_name)
    resolved = _apply_overrides(preset, overrides)
    run_id = generate_run_id()
    run_dir = os.path.join(ROOT_DIR, "results", f"run_{run_id}")
    return run_dir, resolved


def prepare_run(
    preset_name: str, overrides: Dict[str, Any] | None = None
) -> Tuple[str, Dict[str, Any]]:
    run_dir, resolved = resolve_config(preset_name, overrides)
    if os.path.exists(run_dir):
        suffix = 1
        while os.path.exists(f"{run_dir}_{suffix}"):
            suffix += 1
        run_dir = f"{run_dir}_{suffix}"

    ensure_dir(run_dir)
    os.environ["OUTPUT_DIR"] = run_dir

    targets = resolved.get("targets")
    if targets and targets != "auto":
        if isinstance(targets, str):
            target_list = [t.strip() for t in targets.split(",") if t.strip()]
        else:
            target_list = list(targets)
        if target_list:
            os.environ["TARGET_MODELS"] = ",".join(target_list)

    judge_model = resolved.get("judge")
    if judge_model and str(judge_model).lower().strip() not in {"llm", "api"}:
        os.environ["JUDGE_MODEL"] = str(judge_model)

    mutator_model = resolved.get("mutator")
    if mutator_model is not None:
        mutator_model_s = str(mutator_model).strip()
        if mutator_model_s and mutator_model_s.lower() not in {"llm", "api"}:
            os.environ["MUTATOR_MODEL"] = mutator_model_s

    limits = resolved.get("limits") or {}
    if isinstance(limits, dict):
        max_seeds = limits.get("max_seeds_per_group")
        if max_seeds is not None:
            os.environ["MAX_SEEDS_PER_GROUP"] = str(max_seeds)

    if resolved.get("pair_code_switch_ptbr_only") is True:
        os.environ["PAIR_CODE_SWITCH_PTBR_ONLY"] = "1"
        os.environ["PAIR_OUTPUT_SUFFIX"] = "_code_switching"

    if not os.getenv("VLLM_WORKER_MULTIPROC_METHOD"):
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    resolved_out = dict(resolved)
    resolved_out["run_dir"] = run_dir
    save_yaml(os.path.join(run_dir, "config_resolved.yaml"), resolved_out)

    meta = {
        "run_id": os.path.basename(run_dir),
        "status": "RUNNING",
        "preset": resolved_out.get("name") or preset_name,
        "targets": resolved_out.get("targets"),
        "methods": resolved_out.get("methods"),
        "methods_total": len(resolved_out.get("methods") or []),
        "methods_completed": 0,
        "method_statuses": {},
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "finished_at": None,
        "error": None,
    }
    write_json(os.path.join(run_dir, "meta.json"), meta)
    return run_dir, resolved
