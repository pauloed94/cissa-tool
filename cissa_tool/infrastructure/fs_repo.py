"""Filesystem adapters for result metadata."""

from __future__ import annotations

import os
from typing import Any, Dict

from ..domain.naming import RESULT_META_FILENAME
from ..utils import get_latest_result_dir, list_result_dirs, read_json, resolve_result_dir, write_json


def result_meta_path(result_dir: str) -> str:
    return os.path.join(result_dir, RESULT_META_FILENAME)


def read_result_meta(result_dir: str) -> Dict[str, Any]:
    return read_json(result_meta_path(result_dir))


def write_result_meta(result_dir: str, payload: Dict[str, Any]) -> None:
    write_json(result_meta_path(result_dir), payload)


def list_results(results_root: str | None = None) -> list[str]:
    return list_result_dirs(results_root=results_root)


def latest_result(results_root: str | None = None) -> str:
    return get_latest_result_dir(results_root=results_root)


def resolve_result(result_ref: str, results_root: str | None = None) -> str:
    return resolve_result_dir(result_ref=result_ref, results_root=results_root)
