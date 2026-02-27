"""Preset management orchestration service."""

from __future__ import annotations

import logging
from typing import Any

from ..domain.errors import PresetConflictError, PresetNotFoundError
from ..domain.models import PresetCustomizeRequest, PresetDefinition
from ..domain.validation import apply_preset_customization, validate_preset_definition
from ..infrastructure.preset_repo import (
    builtin_preset_exists,
    custom_preset_exists,
    delete_custom_preset as delete_custom_preset_file,
    load_effective_preset,
    list_effective_presets,
    save_custom_preset,
)
from ..runtime import resolve_config
from ..utils import load_yaml

logger = logging.getLogger(__name__)


def list_presets(*, custom_dir: str | None = None, builtin_dir: str | None = None) -> list[PresetDefinition]:
    rows: list[PresetDefinition] = []
    for record in list_effective_presets(custom_dir=custom_dir, builtin_dir=builtin_dir):
        rows.append(
            validate_preset_definition(
                record.payload,
                preset_name=record.name,
                source=record.source,
                path=record.path,
            )
        )
    logger.info("event=preset.list count=%s", len(rows))
    return rows


def show_preset(
    name: str,
    *,
    resolved: bool = False,
    custom_dir: str | None = None,
    builtin_dir: str | None = None,
) -> PresetDefinition:
    if resolved:
        _, payload = resolve_config(name, overrides=None)
        payload_clean = dict(payload)
        payload_clean.pop("result_dir", None)
        out = validate_preset_definition(payload_clean, preset_name=name, source="resolved", path=None)
        logger.info("event=preset.show name=%s source=resolved", out.name)
        return out

    record = load_effective_preset(name, custom_dir=custom_dir, builtin_dir=builtin_dir)
    out = validate_preset_definition(
        record.payload,
        preset_name=record.name,
        source=record.source,
        path=record.path,
    )
    logger.info("event=preset.show name=%s source=%s", out.name, out.source)
    return out


def _default_new_base(name: str) -> PresetDefinition:
    payload: dict[str, Any] = {
        "name": name,
        "description": "",
        "methods": ["baseline_vanilla"],
        "targets": "auto",
        "limits": {"max_seeds_per_group": 2},
        "judge": None,
        "mutator": None,
    }
    return validate_preset_definition(payload, preset_name=name, source="new", path=None)


def customize_preset(
    request: PresetCustomizeRequest,
    *,
    custom_dir: str | None = None,
    builtin_dir: str | None = None,
) -> tuple[PresetDefinition, str]:
    logger.info("event=preset.customize.start name=%s", request.name)
    if request.create_new and request.from_preset:
        raise PresetConflictError("Use either --from <preset> or --new, not both.")

    custom_exists = custom_preset_exists(request.name, custom_dir=custom_dir)
    builtin_exists = builtin_preset_exists(request.name, builtin_dir=builtin_dir)
    if custom_exists and builtin_exists:
        raise PresetConflictError(
            f"Preset name conflict for '{request.name}': both built-in and custom definitions exist. "
            "Rename or delete the custom preset so names stay unique."
        )
    if builtin_exists and not custom_exists:
        raise PresetConflictError(
            f"Preset name '{request.name}' already exists as a built-in preset. "
            "Choose a different custom preset name."
        )

    if custom_exists:
        base_record = load_effective_preset(request.name, custom_dir=custom_dir, builtin_dir=builtin_dir)
        base = validate_preset_definition(
            base_record.payload,
            preset_name=base_record.name,
            source=base_record.source,
            path=base_record.path,
        )
    elif request.from_preset:
        from_record = load_effective_preset(request.from_preset, custom_dir=custom_dir, builtin_dir=builtin_dir)
        base = validate_preset_definition(
            from_record.payload,
            preset_name=request.name,
            source=from_record.source,
            path=from_record.path,
        )
    elif request.create_new:
        base = _default_new_base(request.name)
    else:
        raise PresetConflictError(
            f"Custom preset '{request.name}' does not exist. Use --from <preset> or --new."
        )

    updated = apply_preset_customization(base, request)
    save_path = save_custom_preset(request.name, updated.to_dict(), custom_dir=custom_dir)
    saved = validate_preset_definition(
        load_yaml(save_path),
        preset_name=request.name,
        source="custom",
        path=save_path,
    )
    logger.info("event=preset.customize.done name=%s path=%s", request.name, save_path)
    return saved, save_path


def delete_custom_preset(name: str, *, custom_dir: str | None = None) -> str:
    deleted = delete_custom_preset_file(name, custom_dir=custom_dir)
    logger.info("event=preset.delete name=%s path=%s", name, deleted)
    return deleted


def validate_preset(
    name_or_path: str,
    *,
    custom_dir: str | None = None,
    builtin_dir: str | None = None,
) -> PresetDefinition:
    value = str(name_or_path or "").strip()
    if not value:
        raise PresetNotFoundError("Preset name or path is required.")
    if value.lower().endswith((".yml", ".yaml")) or "/" in value or "\\" in value:
        payload = load_yaml(value)
        out = validate_preset_definition(payload, preset_name=value, source="path", path=value)
    else:
        record = load_effective_preset(value, custom_dir=custom_dir, builtin_dir=builtin_dir)
        out = validate_preset_definition(
            record.payload,
            preset_name=record.name,
            source=record.source,
            path=record.path,
        )
    logger.info("event=preset.validate name=%s source=%s", out.name, out.source)
    return out
