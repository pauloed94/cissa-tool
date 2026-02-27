"""Status service for a single result run."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

from ..domain.errors import ResultNotFoundError
from ..infrastructure.fs_repo import latest_result, read_result_meta, resolve_result

logger = logging.getLogger(__name__)


def get_status(*, result_ref: str | None = None, latest: bool = False) -> Dict[str, Any]:
    try:
        if latest or not result_ref:
            result_dir = latest_result()
        else:
            result_dir = resolve_result(result_ref)
    except FileNotFoundError as exc:
        raise ResultNotFoundError(str(exc)) from exc

    payload = read_result_meta(result_dir)
    if not payload:
        payload = {"result_id": os.path.basename(result_dir), "status": "UNKNOWN"}
    payload["result_dir"] = result_dir
    logger.info("event=status.get result_id=%s status=%s", payload.get("result_id"), payload.get("status"))
    return payload
