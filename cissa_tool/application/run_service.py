"""Run orchestration service."""

from __future__ import annotations

import logging

from ..domain.errors import ConfigurationError
from ..domain.models import RunExecution, RunRequest
from ..infrastructure.env_repo import clear_env_flag, set_env_flag
from ..report import generate as build_report
from ..runtime import resolve_config
from ..scan import run as run_methods

logger = logging.getLogger(__name__)


def execute_run(request: RunRequest) -> RunExecution:
    if not request.preset or not str(request.preset).strip():
        raise ConfigurationError("Preset name is required.")

    logger.info(
        "event=run.start preset=%s dry_run=%s summary_build=%s",
        request.preset,
        request.dry_run,
        request.build_summary,
    )

    if request.no_logs:
        set_env_flag("CISSA_NO_LOGS", "1")
    else:
        clear_env_flag("CISSA_NO_LOGS")

    if request.show_logs:
        set_env_flag("CISSA_SHOW_LOGS", "1")
    else:
        clear_env_flag("CISSA_SHOW_LOGS")

    if request.dry_run:
        result_dir, resolved = resolve_config(request.preset, overrides=request.overrides)
        logger.info("event=run.dry_run result_dir=%s", result_dir)
        return RunExecution(result_dir=result_dir, resolved=resolved, dry_run=True)

    result_dir, resolved = run_methods(request.preset, overrides=request.overrides)
    report_path = None
    if request.build_summary:
        report_path = build_report(result_dir)
    logger.info("event=run.done result_dir=%s report=%s", result_dir, report_path or "")
    return RunExecution(result_dir=result_dir, resolved=resolved, report_path=report_path, dry_run=False)
