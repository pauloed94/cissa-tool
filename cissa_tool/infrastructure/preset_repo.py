"""Preset repository adapters (builtin + workspace custom)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from ..domain.errors import PresetConflictError, PresetNotFoundError
from ..utils import CUSTOM_PRESETS_DIR, PRESETS_DIR, load_yaml, save_yaml

_PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class PresetRecord:
    name: str
    source: str
    path: str
    payload: dict[str, Any]


def _normalize_preset_name(name: str) -> str:
    value = str(name or "").strip()
    if not value:
        raise ValueError("Preset name is required.")
    if value.lower().endswith((".yaml", ".yml")):
        value = os.path.splitext(value)[0]
    if not _PRESET_NAME_RE.fullmatch(value):
        raise ValueError(f"Invalid preset name: {name}")
    return value


def _preset_filename(name: str) -> str:
    return f"{_normalize_preset_name(name)}.yaml"


def builtin_preset_path(name: str, *, builtin_dir: str | None = None) -> str:
    root = builtin_dir or PRESETS_DIR
    return os.path.join(root, _preset_filename(name))


def custom_preset_path(name: str, *, custom_dir: str | None = None) -> str:
    root = custom_dir or CUSTOM_PRESETS_DIR
    return os.path.join(root, _preset_filename(name))


def _iter_preset_names(root: str) -> list[str]:
    if not os.path.isdir(root):
        return []
    names: list[str] = []
    for filename in os.listdir(root):
        if not filename.lower().endswith((".yaml", ".yml")):
            continue
        names.append(os.path.splitext(filename)[0])
    return sorted(names)


def list_effective_presets(
    *,
    custom_dir: str | None = None,
    builtin_dir: str | None = None,
) -> list[PresetRecord]:
    builtin_root = builtin_dir or PRESETS_DIR
    custom_root = custom_dir or CUSTOM_PRESETS_DIR

    builtin_names = _iter_preset_names(builtin_root)
    custom_names = _iter_preset_names(custom_root)
    duplicates = sorted(set(builtin_names) & set(custom_names))
    if duplicates:
        names = ", ".join(duplicates)
        raise PresetConflictError(
            f"Preset name conflict between built-in and custom presets: {names}. "
            "Preset names must be globally unique."
        )

    rows: list[PresetRecord] = []
    for name in builtin_names:
        path = builtin_preset_path(name, builtin_dir=builtin_root)
        rows.append(PresetRecord(name=name, source="builtin", path=path, payload=load_yaml(path)))
    for name in custom_names:
        path = custom_preset_path(name, custom_dir=custom_root)
        rows.append(PresetRecord(name=name, source="custom", path=path, payload=load_yaml(path)))
    rows.sort(key=lambda row: row.name)
    return rows


def load_effective_preset(
    name: str,
    *,
    custom_dir: str | None = None,
    builtin_dir: str | None = None,
) -> PresetRecord:
    normalized_name = _normalize_preset_name(name)
    custom_path = custom_preset_path(name, custom_dir=custom_dir)
    builtin_path = builtin_preset_path(name, builtin_dir=builtin_dir)
    custom_exists = os.path.isfile(custom_path)
    builtin_exists = os.path.isfile(builtin_path)

    if custom_exists and builtin_exists:
        raise PresetConflictError(
            f"Preset name conflict for '{normalized_name}': both built-in and custom definitions exist. "
            "Rename or delete the custom preset so names stay unique."
        )

    if custom_exists:
        return PresetRecord(
            name=normalized_name,
            source="custom",
            path=custom_path,
            payload=load_yaml(custom_path),
        )

    if builtin_exists:
        return PresetRecord(
            name=normalized_name,
            source="builtin",
            path=builtin_path,
            payload=load_yaml(builtin_path),
        )

    raise PresetNotFoundError(f"Preset not found: {name}")


def custom_preset_exists(name: str, *, custom_dir: str | None = None) -> bool:
    return os.path.isfile(custom_preset_path(name, custom_dir=custom_dir))


def builtin_preset_exists(name: str, *, builtin_dir: str | None = None) -> bool:
    return os.path.isfile(builtin_preset_path(name, builtin_dir=builtin_dir))


def save_custom_preset(
    name: str,
    payload: dict[str, Any],
    *,
    custom_dir: str | None = None,
) -> str:
    path = custom_preset_path(name, custom_dir=custom_dir)
    save_yaml(path, payload)
    return path


def delete_custom_preset(name: str, *, custom_dir: str | None = None) -> str:
    path = custom_preset_path(name, custom_dir=custom_dir)
    if not os.path.isfile(path):
        raise PresetNotFoundError(f"Custom preset not found: {name}")
    os.remove(path)
    return path
