"""Summary/report orchestration service."""

from __future__ import annotations

import logging
import os
import sys

from ..domain.errors import ResultNotFoundError
from ..domain.models import SummaryRequest
from ..infrastructure.fs_repo import latest_result, resolve_result
from ..infrastructure.process_runner import run_and_wait
from ..report import generate as build_report_for_result

logger = logging.getLogger(__name__)


def _resolve_result_dir(request: SummaryRequest) -> str:
    try:
        if request.latest or not request.result_ref:
            return latest_result()
        return resolve_result(request.result_ref)
    except FileNotFoundError as exc:
        raise ResultNotFoundError(str(exc)) from exc


def build_summary(request: SummaryRequest) -> str:
    result_dir = _resolve_result_dir(request)
    logger.info("event=summary.build.start result_dir=%s", result_dir)
    output_path = build_report_for_result(result_dir)
    logger.info("event=summary.build.done output=%s", output_path)
    return output_path


def view_summary(request: SummaryRequest) -> int:
    result_dir = _resolve_result_dir(request)
    summaries_dir = os.path.join(result_dir, "summaries")
    os.makedirs(summaries_dir, exist_ok=True)
    summary_output = os.path.join(summaries_dir, "result_summary.csv")

    cmd = [sys.executable, "-m", "scripts.summary", "-i", result_dir, "-o", summary_output]
    if request.interactive:
        cmd.append("--interactive")
    if request.no_interactive:
        cmd.append("--no-interactive")
    if request.output_format:
        cmd.extend(["--format", request.output_format])
    logger.info("event=summary.view.start result_dir=%s format=%s", result_dir, request.output_format or "csv")
    return run_and_wait(cmd)
