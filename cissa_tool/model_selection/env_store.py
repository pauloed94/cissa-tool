from __future__ import annotations

import os
import re
from typing import Dict, Iterable

from ..utils import ROOT_DIR

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LINE_KEY_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")

PROFILE_KEYS = (
    "CISSA_TARGET_PROVIDER",
    "CISSA_TARGET_MODELS",
    "CISSA_MUTATOR_PROVIDER",
    "CISSA_MUTATOR_MODEL",
    "CISSA_JUDGE_PROVIDER",
    "CISSA_JUDGE_MODEL",
    "CISSA_MODEL_ONBOARDED",
)

ONBOARDED_ENV_KEY = "CISSA_MODEL_ONBOARDED"

_ROLE_PROFILE_KEYS = {
    "target": ("CISSA_TARGET_PROVIDER", "CISSA_TARGET_MODELS"),
    "mutator": ("CISSA_MUTATOR_PROVIDER", "CISSA_MUTATOR_MODEL"),
    "judge": ("CISSA_JUDGE_PROVIDER", "CISSA_JUDGE_MODEL"),
}


def env_file_path(root_dir: str = ROOT_DIR) -> str:
    return os.path.join(root_dir, ".env")


def read_dotenv(path: str | None = None) -> Dict[str, str]:
    p = path or env_file_path()
    if not os.path.isfile(p):
        return {}

    out: Dict[str, str] = {}
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            parsed = _parse_env_line(line)
            if parsed is None:
                continue
            k, v = parsed
            out[k] = v
    return out


def read_effective_values(keys: Iterable[str], path: str | None = None) -> Dict[str, str]:
    requested = [str(k).strip() for k in keys if str(k).strip()]
    file_values = read_dotenv(path)
    out: Dict[str, str] = {}
    for key in requested:
        env_value = str(os.getenv(key, "")).strip()
        if env_value:
            out[key] = env_value
            continue
        file_value = str(file_values.get(key, "")).strip()
        if file_value:
            out[key] = file_value
    return out


def load_profile_config(path: str | None = None) -> Dict[str, str]:
    return read_effective_values(PROFILE_KEYS, path=path)


def is_role_profile_configured(role: str, values: Dict[str, str] | None = None, path: str | None = None) -> bool:
    key = str(role or "").strip().lower()
    if key not in _ROLE_PROFILE_KEYS:
        raise ValueError(f"Unsupported role '{role}'.")
    payload = values if values is not None else load_profile_config(path=path)
    provider_key, model_key = _ROLE_PROFILE_KEYS[key]
    return bool(str(payload.get(provider_key, "")).strip() and str(payload.get(model_key, "")).strip())


def is_model_profile_configured(values: Dict[str, str] | None = None, path: str | None = None) -> bool:
    payload = values if values is not None else load_profile_config(path=path)
    return all(is_role_profile_configured(role, values=payload) for role in _ROLE_PROFILE_KEYS.keys())


def is_model_onboarded(values: Dict[str, str] | None = None, path: str | None = None) -> bool:
    payload = values if values is not None else load_profile_config(path=path)
    raw = str(payload.get(ONBOARDED_ENV_KEY, "")).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def upsert_dotenv(updates: Dict[str, str], path: str | None = None) -> str:
    p = path or env_file_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)

    updates_clean = {k: str(v) for k, v in updates.items() if _ENV_KEY_RE.match(str(k))}
    if not updates_clean:
        return p

    existing_lines: list[str]
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            existing_lines = f.readlines()
    else:
        existing_lines = []

    replaced: set[str] = set()
    rendered: list[str] = []
    for line in existing_lines:
        m = _LINE_KEY_RE.match(line)
        if not m:
            rendered.append(line)
            continue
        key = m.group(1)
        if key in updates_clean:
            rendered.append(f"{key}={_format_env_value(updates_clean[key])}\n")
            replaced.add(key)
        else:
            rendered.append(line)

    missing = [k for k in updates_clean.keys() if k not in replaced]
    if missing and rendered and not rendered[-1].endswith("\n"):
        rendered[-1] = rendered[-1] + "\n"
    for key in missing:
        rendered.append(f"{key}={_format_env_value(updates_clean[key])}\n")

    with open(p, "w", encoding="utf-8") as f:
        f.writelines(rendered)
    return p


def apply_updates_to_process_env(updates: Dict[str, str]) -> None:
    for k, v in updates.items():
        if _ENV_KEY_RE.match(str(k)):
            os.environ[str(k)] = str(v)


def _parse_env_line(line: str) -> tuple[str, str] | None:
    s = line.strip()
    if not s or s.startswith("#") or "=" not in s:
        return None
    left, right = s.split("=", 1)
    key = left.strip()
    if key.startswith("export "):
        key = key[len("export ") :].strip()
    if not _ENV_KEY_RE.match(key):
        return None
    value = _parse_env_value(right.strip())
    return key, value


def _parse_env_value(raw: str) -> str:
    if not raw:
        return ""
    if raw.startswith('"') and raw.endswith('"') and len(raw) >= 2:
        body = raw[1:-1]
        return body.replace('\\"', '"').replace("\\\\", "\\")
    if raw.startswith("'") and raw.endswith("'") and len(raw) >= 2:
        return raw[1:-1]
    return raw.split(" #", 1)[0].strip()


def _format_env_value(value: str) -> str:
    s = str(value)
    safe = re.fullmatch(r"[A-Za-z0-9_./:@+-]+", s)
    if safe:
        return s
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'
