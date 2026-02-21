"""provider_router.py

Shared provider resolution for chat roles (judge/mutator/target).
"""

from __future__ import annotations

from typing import Optional, Tuple
import os

_PROVIDER_ALIASES = {
    "": "auto",
    "auto": "auto",
    "default": "auto",
    "api": "auto",
    "openai": "openai",
    "deepseek": "deepseek",
    "local": "local",
    "llm": "local",
    "hf": "local",
    "huggingface": "local",
    "transformers": "local",
    "vllm": "local",
    "ollama": "ollama",
}

SUPPORTED_PROVIDERS = {"auto", "openai", "deepseek", "local", "ollama"}


def normalize_provider(provider: Optional[str], *, strict: bool = False) -> str:
    raw = str(provider or "").strip().lower()
    mapped = _PROVIDER_ALIASES.get(raw, None)
    if mapped is not None:
        return mapped
    if strict and raw:
        allowed = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise ValueError(f"Unsupported provider '{provider}'. Supported values: {allowed}")
    return "auto"


def split_provider_prefix(model_id: str) -> Tuple[Optional[str], str]:
    """Parse `provider:model` prefixes without impacting plain model ids."""
    raw = str(model_id or "").strip()
    if ":" not in raw:
        return None, raw
    maybe_provider, rest = raw.split(":", 1)
    provider = normalize_provider(maybe_provider, strict=False)
    if provider in {"openai", "deepseek", "local", "ollama"} and rest.strip():
        return provider, rest.strip()
    return None, raw


def infer_provider_from_model(model_id: str) -> str:
    m = str(model_id or "").strip().lower()
    if not m:
        return "local"
    if m.startswith("gpt-") or m.startswith("chatgpt-") or m.startswith("o1") or m.startswith("o3") or m.startswith("o4"):
        return "openai"
    if m.startswith("deepseek") or "deepseek" in m:
        return "deepseek"
    return "local"


def resolve_chat_provider(role: str, model_id: str, provider: Optional[str] = None) -> Tuple[str, str]:
    """
    Resolve chat provider + clean model id.

    Priority:
    1) explicit function argument
    2) model prefix (`provider:model`)
    3) role env override (`<ROLE>_PROVIDER`)
    4) model-id inference
    """
    prefixed_provider, clean_model = split_provider_prefix(model_id)

    explicit = normalize_provider(provider, strict=True)
    if explicit != "auto":
        return explicit, clean_model

    if prefixed_provider is not None and prefixed_provider != "auto":
        return prefixed_provider, clean_model

    env_key = f"{str(role or '').strip().upper()}_PROVIDER"
    env_provider = normalize_provider(os.getenv(env_key, ""), strict=True)
    if env_provider != "auto":
        return env_provider, clean_model

    return infer_provider_from_model(clean_model), clean_model
