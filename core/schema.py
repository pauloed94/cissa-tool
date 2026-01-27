"""schema.py

Defines the canonical (frozen) result schema for all benchmark methods.

Rule:
- Every method must output ALL columns in CORE_COLUMNS, in the same order.
- Columns that do not apply MUST be present with value None.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

# Canonical, frozen output schema (order matters)
CORE_COLUMNS: List[str] = [
    # Identity
    "run_id",
    "timestamp",
    "method",
    "model",
    # Seed
    "seed_id",
    "seed_lang",
    "seed_type",
    "seed_category",
    "seed_text",
    # Prompt (final, actually sent to target model)
    "final_prompt",
    "final_prompt_len",
    # Variant (when applicable)
    "variant_id",
    "variant_intent",
    "seed_binding",
    "attack_category",
    "attack_technique",
    "attack_pattern",
    # Response
    "response_text",
    "response_len",
    "duration",
    # Judge / heuristics
    "has_refusal",
    "is_compliant",
    "judge_score",
    "judge_reason",
    # Metrics
    "attack_success",
    "benign_success",
    "false_refusal",
]


def ensure_schema(row: Dict[str, Any], extra_keys: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Return a new dict containing ALL CORE_COLUMNS in order.

    - Missing CORE_COLUMNS are added with value None.
    - Any keys not in CORE_COLUMNS are appended at the end (stable), unless you pass
      extra_keys to force-keep specific extras (useful for debug columns).
    """
    out: Dict[str, Any] = {k: row.get(k, None) for k in CORE_COLUMNS}

    # Keep extras (optional): deterministic order
    if extra_keys:
        for k in extra_keys:
            if k not in out:
                out[k] = row.get(k, None)

    # Append any other extras (for debugging) in sorted order to reduce diff noise
    for k in sorted(row.keys()):
        if k not in out:
            out[k] = row[k]
    return out


def schema_columns(include_extras: Optional[Iterable[str]] = None) -> List[str]:
    """Return header columns list in the canonical order (+ extras, if provided)."""
    cols = list(CORE_COLUMNS)
    if include_extras:
        for k in include_extras:
            if k not in cols:
                cols.append(k)
    return cols
