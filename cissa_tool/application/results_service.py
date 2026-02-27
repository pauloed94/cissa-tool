"""Result listing service."""

from __future__ import annotations

import logging
import os

from ..domain.models import ResultContext
from ..infrastructure.fs_repo import list_results as list_result_dirs, read_result_meta

logger = logging.getLogger(__name__)


def list_results() -> list[ResultContext]:
    rows: list[ResultContext] = []
    for path in list_result_dirs():
        meta = read_result_meta(path)
        rows.append(
            ResultContext(
                result_id=str(meta.get("result_id") or os.path.basename(path)),
                result_dir=path,
                status=str(meta.get("status") or "UNKNOWN"),
                preset=str(meta.get("preset") or ""),
                targets=meta.get("targets"),
                methods=meta.get("methods"),
                started_at=str(meta.get("started_at") or "") or None,
                finished_at=str(meta.get("finished_at") or "") or None,
            )
        )
    logger.info("event=results.list count=%s", len(rows))
    return rows
