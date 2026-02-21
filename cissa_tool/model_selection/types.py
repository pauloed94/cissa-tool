from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple

RoleName = Literal["target", "mutator", "judge"]
ROLE_NAMES: Tuple[RoleName, ...] = ("target", "mutator", "judge")


@dataclass(frozen=True)
class RoleSpec:
    role: RoleName
    label: str
    provider_env_key: str
    model_env_key: str
    allows_multiple_models: bool


@dataclass(frozen=True)
class RoleSelectionResult:
    role: RoleName
    provider: str
    models: Tuple[str, ...]
    persisted_keys: Tuple[str, ...]


ROLE_SPECS: Dict[RoleName, RoleSpec] = {
    "target": RoleSpec(
        role="target",
        label="Target",
        provider_env_key="CISSA_TARGET_PROVIDER",
        model_env_key="CISSA_TARGET_MODELS",
        allows_multiple_models=True,
    ),
    "mutator": RoleSpec(
        role="mutator",
        label="Mutator",
        provider_env_key="CISSA_MUTATOR_PROVIDER",
        model_env_key="CISSA_MUTATOR_MODEL",
        allows_multiple_models=False,
    ),
    "judge": RoleSpec(
        role="judge",
        label="Judge",
        provider_env_key="CISSA_JUDGE_PROVIDER",
        model_env_key="CISSA_JUDGE_MODEL",
        allows_multiple_models=False,
    ),
}


def get_role_spec(role: str) -> RoleSpec:
    key = str(role or "").strip().lower()
    if key not in ROLE_SPECS:
        allowed = ", ".join(ROLE_NAMES)
        raise ValueError(f"Unsupported role '{role}'. Expected one of: {allowed}")
    return ROLE_SPECS[key]  # type: ignore[index]
