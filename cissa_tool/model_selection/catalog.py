from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .types import RoleName

ProviderChoice = Tuple[str, str]

_PROVIDER_CHOICES: Tuple[ProviderChoice, ...] = (
    ("openai", "OpenAI"),
    ("deepseek", "Deepseek"),
    ("local", "Local"),
)

_LOCAL_BACKEND_CHOICES: Tuple[ProviderChoice, ...] = (
    ("ollama", "Local via Ollama"),
    ("local", "Local via HuggingFace/Transformers"),
)

_MODEL_PRESETS: Dict[str, Dict[str, List[str]]] = {
    "target": {
        "openai": ["gpt-4o-mini", "gpt-4o", "o3-mini"],
        "deepseek": ["deepseek-chat", "deepseek-reasoner"],
        "local": [
            "google/gemma-3-4b-it",
            "CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it",
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
        ],
        "ollama": ["llama3.2", "mistral", "phi3"],
    },
    "mutator": {
        "openai": ["gpt-4o-mini", "gpt-4o"],
        "deepseek": ["deepseek-chat", "deepseek-reasoner"],
        "local": [
            "google/gemma-3-4b-it",
            "CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it",
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
        ],
        "ollama": ["llama3.2", "qwen2.5", "mistral"],
    },
    "judge": {
        "openai": ["gpt-4o-mini", "gpt-4o"],
        "deepseek": ["deepseek-chat", "deepseek-reasoner"],
        "local": [
            "google/gemma-3-4b-it",
            "CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it",
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
        ],
        "ollama": ["llama3.2", "qwen2.5", "mistral"],
    },
}


def provider_choices() -> Sequence[ProviderChoice]:
    return _PROVIDER_CHOICES


def local_backend_choices() -> Sequence[ProviderChoice]:
    return _LOCAL_BACKEND_CHOICES


def model_presets(role: RoleName, provider: str) -> List[str]:
    role_map = _MODEL_PRESETS.get(role, {})
    return list(role_map.get(str(provider or "").strip().lower(), []))


def normalize_models(raw: str, *, allow_multiple: bool) -> List[str]:
    parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    if not parts:
        raise ValueError("At least one model id is required.")

    deduped: List[str] = []
    for item in parts:
        if item not in deduped:
            deduped.append(item)

    if not allow_multiple and len(deduped) > 1:
        raise ValueError("This role only accepts one model.")
    return deduped


def to_models_csv(models: Sequence[str]) -> str:
    return ",".join(str(m).strip() for m in models if str(m).strip())
