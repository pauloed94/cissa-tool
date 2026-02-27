"""Environment variable adapters."""

from __future__ import annotations

import os


def set_env_flag(key: str, value: str) -> None:
    os.environ[str(key)] = str(value)


def clear_env_flag(key: str) -> None:
    os.environ.pop(str(key), None)

