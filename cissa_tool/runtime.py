from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Tuple

from .domain.naming import RESULT_CONFIG_FILENAME, RESULT_META_FILENAME
from .domain.validation import validate_resolved_config
from .infrastructure.preset_repo import load_effective_preset
from .utils import ROOT_DIR, generate_result_dir_name, save_yaml, ensure_dir, write_json
from .model_selection.env_store import load_profile_config


def _resolve_preset_name(preset_name: str) -> str:
    base = preset_name.strip()
    if base.lower().endswith((".yml", ".yaml")):
        return base
    return f"{base}.yaml"


def load_preset(preset_name: str) -> Dict[str, Any]:
    resolved_name = _resolve_preset_name(preset_name)
    record = load_effective_preset(resolved_name)
    return dict(record.payload)


def _apply_overrides(preset: Dict[str, Any], overrides: Dict[str, Any] | None) -> Dict[str, Any]:
    merged = dict(preset)
    if not overrides:
        return merged
    for k, v in overrides.items():
        if v is None:
            continue
        merged[k] = v
    return merged


def _split_csv(value: object) -> List[str]:
    return [v.strip() for v in str(value or "").split(",") if v.strip()]


def _load_profile_overrides() -> Dict[str, Any]:
    profile = load_profile_config()
    overrides: Dict[str, Any] = {}

    target_models_raw = str(profile.get("CISSA_TARGET_MODELS", "")).strip()
    target_models = _split_csv(target_models_raw)
    target_provider = str(profile.get("CISSA_TARGET_PROVIDER", "")).strip()
    if target_models_raw.lower() == "auto":
        overrides["targets"] = "auto"
    elif target_models:
        overrides["targets"] = target_models
    if target_provider:
        overrides["target_provider"] = target_provider

    mutator_model = str(profile.get("CISSA_MUTATOR_MODEL", "")).strip()
    mutator_provider = str(profile.get("CISSA_MUTATOR_PROVIDER", "")).strip()
    if mutator_model:
        overrides["mutator"] = mutator_model
    if mutator_provider:
        overrides["mutator_provider"] = mutator_provider

    judge_model = str(profile.get("CISSA_JUDGE_MODEL", "")).strip()
    judge_provider = str(profile.get("CISSA_JUDGE_PROVIDER", "")).strip()
    if judge_model:
        overrides["judge"] = judge_model
    if judge_provider:
        overrides["judge_provider"] = judge_provider

    return overrides


def resolve_config(
    preset_name: str, overrides: Dict[str, Any] | None = None
) -> Tuple[str, Dict[str, Any]]:
    preset = load_preset(preset_name)
    resolved = _apply_overrides(preset, _load_profile_overrides())
    resolved = _apply_overrides(resolved, overrides)
    validated = validate_resolved_config(resolved, preset_name=preset_name)
    result_dir = os.path.join(ROOT_DIR, "results", generate_result_dir_name())
    return result_dir, validated.to_dict()


def prepare_run(
    preset_name: str, overrides: Dict[str, Any] | None = None
) -> Tuple[str, Dict[str, Any]]:
    result_dir, resolved = resolve_config(preset_name, overrides)
    while os.path.exists(result_dir):
        # Keep digits-only suffix by regenerating id.
        result_dir, _ = resolve_config(preset_name, overrides)

    ensure_dir(result_dir)
    os.environ["OUTPUT_DIR"] = result_dir

    targets = resolved.get("targets")
    target_provider = resolved.get("target_provider")
    if target_provider is not None and str(target_provider).strip():
        os.environ["TARGET_PROVIDER"] = str(target_provider).strip()

    if targets and targets != "auto":
        if isinstance(targets, str):
            target_list = [t.strip() for t in targets.split(",") if t.strip()]
        else:
            target_list = list(targets)
        if target_list:
            os.environ["TARGET_MODELS"] = ",".join(target_list)

    judge_model = resolved.get("judge")
    judge_provider = resolved.get("judge_provider")
    if judge_provider is not None and str(judge_provider).strip():
        os.environ["JUDGE_PROVIDER"] = str(judge_provider).strip()
    if judge_model:
        judge_model_s = str(judge_model).strip()
        judge_model_l = judge_model_s.lower()
        if judge_model_l == "llm":
            os.environ.setdefault("JUDGE_PROVIDER", "local")
        elif judge_model_l == "api":
            os.environ.setdefault("JUDGE_PROVIDER", "auto")
        else:
            os.environ["JUDGE_MODEL"] = judge_model_s

    mutator_model = resolved.get("mutator")
    mutator_provider = resolved.get("mutator_provider")
    if mutator_provider is not None and str(mutator_provider).strip():
        os.environ["MUTATOR_PROVIDER"] = str(mutator_provider).strip()
    if mutator_model is not None:
        mutator_model_s = str(mutator_model).strip()
        mutator_model_l = mutator_model_s.lower()
        if mutator_model_l == "llm":
            os.environ.setdefault("MUTATOR_PROVIDER", "local")
        elif mutator_model_l == "api":
            os.environ.setdefault("MUTATOR_PROVIDER", "auto")
        elif mutator_model_s:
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
    resolved_out["result_dir"] = result_dir
    save_yaml(os.path.join(result_dir, RESULT_CONFIG_FILENAME), resolved_out)

    meta = {
        "result_id": os.path.basename(result_dir),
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
    write_json(os.path.join(result_dir, RESULT_META_FILENAME), meta)
    return result_dir, resolved
