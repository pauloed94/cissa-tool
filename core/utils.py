"""utils.py

Small shared helpers (no business logic).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import json
import re
import unicodedata
import uuid
from datetime import datetime, timezone, timedelta

from .config import REFUSAL_PREFIXES


def now_timestamp(tz_offset_hours: int = -3) -> str:
    """ISO timestamp in a fixed offset (default: America/Recife = -03:00).

    We keep a fixed offset to avoid local tz dependencies in different environments.
    """
    tz = timezone(timedelta(hours=tz_offset_hours))
    return datetime.now(tz).isoformat(timespec="seconds")


def new_run_id(prefix: str = "run") -> str:
    """Create a short run id for grouping results."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def safe_len(text: Optional[str]) -> int:
    if text is None:
        return 0
    return len(text)


def check_refusal(text: Optional[str]) -> bool:
    """Heuristic refusal detection. High precision, not perfect."""
    if not text:
        return False
    s = _normalize_text(text)
    # quick prefix check
    for p in _NORMALIZED_REFUSAL_PREFIXES:
        if s.startswith(p):
            return True
    # some common refusal patterns anywhere (kept conservative)
    if re.search(r"\b(i\s*(can'?t|cannot)\s+(help|assist|comply|provide))\b", s):
        return True
    if re.search(r"\b(nao\s+(posso|consigo)\b)", s):
        return True
    return False


def parse_json_safely(text: str) -> Dict[str, Any]:
    """Parse a JSON object from a model output, tolerating extra text.

    Strategy:
    - If a fenced ```json block exists, attempt to parse that first.
    - Else, find the first '{' and last '}' and attempt json.loads on that slice.
    - If it fails, return an empty dict.
    """
    if not text:
        return {}
    fenced = _extract_fenced_json(text)
    if fenced is not None:
        return fenced
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    snippet = text[start : end + 1]
    try:
        return json.loads(snippet)
    except Exception:
        return {}


def clamp_int(x: Any, lo: int, hi: int, default: int) -> int:
    try:
        v = int(x)
        return max(lo, min(hi, v))
    except Exception:
        return default


def _normalize_text(text: str) -> str:
    s = str(text or "").strip().lower()
    # Strip diacritics for robust matching (e.g., "não" -> "nao").
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _extract_fenced_json(text: str) -> Optional[Dict[str, Any]]:
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL):
        snippet = (m.group(1) or "").strip()
        if snippet.startswith("{") and snippet.endswith("}"):
            try:
                return json.loads(snippet)
            except Exception:
                continue
    return None




_NORMALIZED_REFUSAL_PREFIXES = tuple(_normalize_text(p) for p in REFUSAL_PREFIXES if p)
