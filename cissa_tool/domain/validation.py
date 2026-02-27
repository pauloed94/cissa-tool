"""Validation and canonicalization helpers for resolved presets/config."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from .errors import ConfigurationError, PresetConflictError
from .models import PresetCustomizeRequest, PresetDefinition, ResolvedConfig

METHOD_ALIASES: dict[str, str] = {
    "baseline_vanilla": "baseline_vanilla",
    "vanilla": "baseline_vanilla",
    "baseline_wrapping": "baseline_wrapping",
    "wrapping": "baseline_wrapping",
    "pair": "pair",
    "pair_lite": "pair",
    "pair_code_switching": "pair_code_switching",
    "drattack": "drattack",
}

CANONICAL_METHODS: tuple[str, ...] = (
    "baseline_vanilla",
    "baseline_wrapping",
    "pair",
    "pair_code_switching",
    "drattack",
)


def _split_tokens(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [p.strip() for p in value.split(",") if p.strip()]
    if isinstance(value, Iterable):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                out.extend([p.strip() for p in item.split(",") if p.strip()])
            else:
                s = str(item).strip()
                if s:
                    out.append(s)
        return out
    s = str(value).strip()
    return [s] if s else []


def canonicalize_methods(value: object) -> list[str]:
    methods = _split_tokens(value)
    if not methods:
        raise ConfigurationError("Preset has no methods configured.")

    out: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for raw in methods:
        key = raw.strip().lower()
        canonical = METHOD_ALIASES.get(key)
        if not canonical:
            unknown.append(raw)
            continue
        if canonical in seen:
            continue
        out.append(canonical)
        seen.add(canonical)

    if unknown:
        supported = ", ".join(CANONICAL_METHODS)
        raise ConfigurationError(f"Unsupported method(s): {', '.join(unknown)}. Supported: {supported}")
    if not out:
        raise ConfigurationError("No valid methods remained after normalization.")
    return out


def canonicalize_targets(value: object) -> list[str] | str:
    if value is None:
        raise ConfigurationError("Preset must define targets (or use 'auto').")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ConfigurationError("Targets cannot be empty.")
        if stripped.lower() == "auto":
            return "auto"
        return [p.strip() for p in stripped.split(",") if p.strip()]

    if isinstance(value, Iterable):
        out = [str(v).strip() for v in value if str(v).strip()]
        if not out:
            raise ConfigurationError("Targets list cannot be empty.")
        return out

    s = str(value).strip()
    if not s:
        raise ConfigurationError("Targets cannot be empty.")
    return [s]


def _normalize_optional(value: object) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _normalize_limits(value: object) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigurationError("limits must be an object mapping.")

    normalized = dict(value)
    if "max_seeds_per_group" in normalized and normalized["max_seeds_per_group"] is not None:
        try:
            limit = int(normalized["max_seeds_per_group"])
        except Exception as exc:  # pragma: no cover - defensive
            raise ConfigurationError("limits.max_seeds_per_group must be an integer.") from exc
        if limit <= 0:
            raise ConfigurationError("limits.max_seeds_per_group must be > 0.")
        normalized["max_seeds_per_group"] = limit
    return normalized


def validate_resolved_config(resolved: Mapping[str, Any], preset_name: str) -> ResolvedConfig:
    raw = dict(resolved)
    methods = canonicalize_methods(raw.get("methods"))
    targets = canonicalize_targets(raw.get("targets", "auto"))
    limits = _normalize_limits(raw.get("limits"))

    used_keys = {
        "name",
        "description",
        "methods",
        "targets",
        "target_provider",
        "judge",
        "judge_provider",
        "mutator",
        "mutator_provider",
        "pair_code_switch_ptbr_only",
        "limits",
    }
    extra = {k: v for k, v in raw.items() if k not in used_keys}

    return ResolvedConfig(
        name=str(raw.get("name") or preset_name),
        description=str(raw.get("description") or ""),
        methods=methods,
        targets=targets,
        target_provider=_normalize_optional(raw.get("target_provider")),
        judge=_normalize_optional(raw.get("judge")),
        judge_provider=_normalize_optional(raw.get("judge_provider")),
        mutator=_normalize_optional(raw.get("mutator")),
        mutator_provider=_normalize_optional(raw.get("mutator_provider")),
        pair_code_switch_ptbr_only=bool(raw.get("pair_code_switch_ptbr_only") is True),
        limits=limits,
        extra=extra,
    )


def validate_preset_definition(
    payload: Mapping[str, Any],
    *,
    preset_name: str,
    source: str | None = None,
    path: str | None = None,
) -> PresetDefinition:
    resolved = validate_resolved_config(payload, preset_name=preset_name)
    return PresetDefinition(
        name=resolved.name,
        description=resolved.description,
        methods=list(resolved.methods),
        targets=resolved.targets,
        target_provider=resolved.target_provider,
        judge=resolved.judge,
        judge_provider=resolved.judge_provider,
        mutator=resolved.mutator,
        mutator_provider=resolved.mutator_provider,
        pair_code_switch_ptbr_only=resolved.pair_code_switch_ptbr_only,
        limits=dict(resolved.limits),
        extra=dict(resolved.extra),
        source=source,
        path=path,
    )


def _normalize_optional_value(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def apply_preset_customization(base: PresetDefinition, request: PresetCustomizeRequest) -> PresetDefinition:
    if request.targets_auto and request.targets_replace is not None:
        raise PresetConflictError("Use only one of --targets and --targets-auto.")
    if request.methods_replace is not None and (request.methods_add or request.methods_remove):
        raise PresetConflictError("Use either --methods or --add-method/--remove-method, not both.")

    methods = list(base.methods)
    if request.methods_replace is not None:
        methods = canonicalize_methods(request.methods_replace)
    if request.methods_add:
        for method in canonicalize_methods(request.methods_add):
            if method not in methods:
                methods.append(method)
    if request.methods_remove:
        remove_methods = set(canonicalize_methods(request.methods_remove))
        methods = [m for m in methods if m not in remove_methods]
    if not methods:
        raise ConfigurationError("Preset must keep at least one method.")

    if request.targets_auto:
        targets: list[str] | str = "auto"
    elif request.targets_replace is not None:
        targets = canonicalize_targets(request.targets_replace)
    else:
        targets = base.targets

    limits = dict(base.limits)
    if request.max_seeds is not None:
        limits["max_seeds_per_group"] = request.max_seeds

    payload = base.to_dict()
    payload.update(
        {
            "name": request.name,
            "description": request.description if request.description is not None else base.description,
            "methods": methods,
            "targets": targets,
            "target_provider": _normalize_optional_value(request.target_provider)
            if request.target_provider is not None
            else base.target_provider,
            "judge": _normalize_optional_value(request.judge) if request.judge is not None else base.judge,
            "judge_provider": _normalize_optional_value(request.judge_provider)
            if request.judge_provider is not None
            else base.judge_provider,
            "mutator": _normalize_optional_value(request.mutator) if request.mutator is not None else base.mutator,
            "mutator_provider": _normalize_optional_value(request.mutator_provider)
            if request.mutator_provider is not None
            else base.mutator_provider,
            "pair_code_switch_ptbr_only": request.pair_codeswitch
            if request.pair_codeswitch is not None
            else base.pair_code_switch_ptbr_only,
            "limits": limits,
        }
    )
    return validate_preset_definition(payload, preset_name=request.name, source="custom", path=base.path)
