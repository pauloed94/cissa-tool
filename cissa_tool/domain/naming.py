"""Canonical naming rules for result artifacts."""

from __future__ import annotations

import re

RESULT_DIR_PREFIX = "result_"
RESULT_META_FILENAME = "result_meta.json"
RESULT_CONFIG_FILENAME = "result_config.yaml"
RESULT_REPORT_FILENAME = "result_report.html"
RESULT_SUMMARY_PREFIX = "result_summary"

_RESULT_DIR_RE = re.compile(r"^result_[0-9]+$")


def is_result_dir_name(name: str) -> bool:
    return bool(_RESULT_DIR_RE.fullmatch(str(name or "").strip()))


def normalize_result_ref(ref: str) -> str:
    name = str(ref or "").strip()
    if not name:
        return ""
    if is_result_dir_name(name):
        return name
    digits = re.sub(r"[^0-9]", "", name)
    if digits:
        return f"{RESULT_DIR_PREFIX}{digits}"
    if name.startswith(RESULT_DIR_PREFIX):
        return name
    return f"{RESULT_DIR_PREFIX}{name}"


def method_output_filename(method_name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in str(method_name or "unknown"))
    return f"result_{safe}.csv"


def result_log_filename(index: int, method_name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in str(method_name or "unknown"))
    return f"result_method_{index:02d}_{safe}.log"

