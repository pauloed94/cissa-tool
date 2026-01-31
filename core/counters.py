"""counters.py

Global counters for model calls (for audit/cost/perf).
"""

from __future__ import annotations

from typing import Dict

# key: "provider|role|model"
_COUNTS: Dict[str, int] = {}


def increment(*, provider: str, role: str, model: str) -> None:
    key = f"{provider}|{role}|{model}"
    _COUNTS[key] = _COUNTS.get(key, 0) + 1


def snapshot() -> Dict[str, int]:
    return dict(_COUNTS)


def reset() -> None:
    _COUNTS.clear()
