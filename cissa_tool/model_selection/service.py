from __future__ import annotations

import os
from typing import Dict, List, Sequence

from .catalog import (
    local_backend_choices,
    model_presets,
    provider_choices,
    to_models_csv,
)
from .env_store import (
    apply_updates_to_process_env,
    read_effective_values,
    upsert_dotenv,
)
from .prompts import choose_models, choose_models_to_remove, choose_option, prompt_secret
from .types import RoleSelectionResult, get_role_spec


def configure_role(role: str) -> RoleSelectionResult:
    spec = get_role_spec(role)
    existing = read_effective_values(
        (
            spec.provider_env_key,
            spec.model_env_key,
            "OPENAI_API_KEY",
            "DEEPSEEK_API_KEY",
            "LOCAL_BACKEND",
            "LOCAL_DEVICE",
        )
    )

    print(f"=== Configure {spec.label} Model ===")
    current_provider = str(existing.get(spec.provider_env_key, "")).strip().lower() or None
    provider_default = _provider_default_for_role(spec.role, existing, current_provider)
    provider = choose_option("Select provider:", provider_choices(), default_key=provider_default)
    if provider == "local":
        local_backend_default = current_provider if current_provider in {"local", "ollama"} else None
        provider = choose_option("Select local backend:", local_backend_choices(), default_key=local_backend_default)

    current_models = _split_models(existing.get(spec.model_env_key, ""))
    models = choose_models(
        title="Select model(s):",
        presets=model_presets(spec.role, provider),
        allow_multiple=spec.allows_multiple_models,
        default_models=current_models,
    )

    updates: Dict[str, str] = {
        spec.provider_env_key: provider,
        spec.model_env_key: to_models_csv(models),
    }
    if provider == "local":
        local_device = str(existing.get("LOCAL_DEVICE", "")).strip().lower() or "auto"
        updates["LOCAL_BACKEND"] = "transformers"
        updates["LOCAL_DEVICE"] = local_device

    if provider == "deepseek":
        updates["DEEPSEEK_API_KEY"] = prompt_secret("Enter DEEPSEEK_API_KEY: ")
    elif provider == "openai":
        if not str(existing.get("OPENAI_API_KEY", "")).strip():
            updates["OPENAI_API_KEY"] = prompt_secret("Enter OPENAI_API_KEY: ")

    path = upsert_dotenv(updates)
    apply_updates_to_process_env(updates)

    print(f"Saved settings in: {path}")
    print(f"Provider: {provider}")
    print(f"Model(s): {', '.join(models) if models else '(none)'}")

    return RoleSelectionResult(
        role=spec.role,
        provider=provider,
        models=tuple(models),
        persisted_keys=tuple(sorted(updates.keys())),
    )


def remove_role_models(
    role: str,
    *,
    remove_models: Sequence[str] | None = None,
    remove_all: bool = False,
    interactive: bool = False,
) -> RoleSelectionResult:
    spec = get_role_spec(role)
    existing = read_effective_values((spec.provider_env_key, spec.model_env_key))
    provider = str(existing.get(spec.provider_env_key, "")).strip() or "auto"
    current_models = _split_models(existing.get(spec.model_env_key, ""))

    if not current_models:
        print(f"No configured models found for {spec.label.lower()}.")
        return RoleSelectionResult(
            role=spec.role,
            provider=provider,
            models=tuple(),
            persisted_keys=tuple(),
        )

    if remove_all:
        updated_models: List[str] = []
        removed_models = list(current_models)
    elif interactive:
        updated = choose_models_to_remove(current_models)
        if updated is None:
            print("No changes applied.")
            return RoleSelectionResult(
                role=spec.role,
                provider=provider,
                models=tuple(current_models),
                persisted_keys=tuple(),
            )
        updated_models = list(updated)
        removed_models = [m for m in current_models if m not in set(updated_models)]
    else:
        targets = _split_models(",".join(str(x) for x in (remove_models or [])))
        if not targets:
            raise ValueError("No models provided for removal.")
        target_set = set(targets)
        updated_models = [m for m in current_models if m not in target_set]
        removed_models = [m for m in current_models if m in target_set]
        missing = [m for m in targets if m not in set(current_models)]
        if missing:
            print(f"Warning: not found in current selection: {', '.join(missing)}")

    if removed_models == [] and not remove_all:
        print("No matching models were removed.")
        return RoleSelectionResult(
            role=spec.role,
            provider=provider,
            models=tuple(current_models),
            persisted_keys=tuple(),
        )

    updates = {spec.model_env_key: to_models_csv(updated_models)}
    path = upsert_dotenv(updates)
    apply_updates_to_process_env(updates)

    print(f"Saved settings in: {path}")
    print(f"Role: {spec.label}")
    print(f"Provider: {provider}")
    print(f"Removed: {', '.join(removed_models) if removed_models else '(none)'}")
    print(f"Model(s) now: {', '.join(updated_models) if updated_models else '(none)'}")

    return RoleSelectionResult(
        role=spec.role,
        provider=provider,
        models=tuple(updated_models),
        persisted_keys=tuple(sorted(updates.keys())),
    )


def _split_models(raw: str) -> List[str]:
    return [p.strip() for p in str(raw or "").split(",") if p.strip()]


def _provider_default_for_role(
    role: str,
    existing: Dict[str, str],
    current_provider: str | None,
) -> str:
    if current_provider:
        if current_provider in {"local", "ollama"}:
            return "local"
        return current_provider

    key = str(role or "").strip().lower()
    if key == "target":
        return "local"

    has_openai = bool(str(existing.get("OPENAI_API_KEY", "")).strip() or str(os.getenv("OPENAI_API_KEY", "")).strip())
    has_deepseek = bool(
        str(existing.get("DEEPSEEK_API_KEY", "")).strip() or str(os.getenv("DEEPSEEK_API_KEY", "")).strip()
    )
    if has_openai:
        return "openai"
    if has_deepseek:
        return "deepseek"
    return "openai"
