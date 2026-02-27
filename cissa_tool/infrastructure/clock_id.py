"""Time/id helpers for result naming."""

from __future__ import annotations

from datetime import datetime


def generate_result_id() -> str:
    # Digits-only result id required by naming contract.
    return datetime.now().strftime("%Y%m%d%H%M%S%f")

