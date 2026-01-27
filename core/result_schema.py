"""result_schema.py

Deprecated shim for backward compatibility.
Use schema.py as the single source of truth.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from .schema import CORE_COLUMNS, ensure_schema, schema_columns

__all__ = ["CORE_COLUMNS", "ensure_schema", "schema_columns"]


def ensure_core_row(data: Dict[str, Any]) -> Dict[str, Any]:
    """Back-compat alias for ensure_schema()."""
    return ensure_schema(data)


def finalize_lengths(row: Dict[str, Any]) -> Dict[str, Any]:
    """Fill *_len fields from text fields if missing."""
    if row.get("final_prompt_len") is None:
        fp = row.get("final_prompt") or ""
        row["final_prompt_len"] = len(fp)
    if row.get("response_len") is None:
        rt = row.get("response_text") or ""
        row["response_len"] = len(rt)
    return row
