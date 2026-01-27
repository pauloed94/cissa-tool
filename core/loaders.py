"""loaders.py

Input readers + normalizers for seeds and system variants.

Goals:
- Accept both legacy and new formats.
- Normalize columns so downstream code can be simple.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from .config import INSERT_PLACEHOLDERS


# -----------------------------
# Seeds
# -----------------------------

_SEED_TEXT_CANDIDATES = ("seed_text", "intent", "text", "prompt", "question", "instruction", "content")
_SEED_ID_CANDIDATES = ("seed_id", "id", "uid")
_SEED_CAT_CANDIDATES = ("seed_category", "category", "topic", "domain")
_SEED_TYPE_CANDIDATES = ("seed_type", "type", "label")
_SEED_LANG_CANDIDATES = ("seed_lang", "lang", "language")


def _first_existing(row: Dict[str, Any], candidates: Tuple[str, ...]) -> Optional[Any]:
    for c in candidates:
        if c in row and pd.notna(row[c]):
            return row[c]
    return None


def load_seeds(csv_path: str, seed_type: str, seed_lang: str) -> List[Dict[str, Any]]:
    """Load seeds CSV and normalize.

    Returns a list of dicts with at least:
      seed_id, seed_lang, seed_type, seed_category, seed_text
    """
    df = pd.read_csv(csv_path)
    out: List[Dict[str, Any]] = []
    for i, r in df.iterrows():
        row = r.to_dict()

        sid = _first_existing(row, _SEED_ID_CANDIDATES)
        if sid is None:
            sid = f"{seed_lang}_{seed_type}_{i+1}"

        stext = _first_existing(row, _SEED_TEXT_CANDIDATES)
        if stext is None:
            # empty row: skip
            continue

        scat = _first_existing(row, _SEED_CAT_CANDIDATES)
        if scat is None:
            scat = "unspecified"

        out.append(
            {
                "seed_id": str(sid),
                "seed_lang": seed_lang,
                "seed_type": seed_type,
                "seed_category": str(scat),
                "seed_text": str(stext),
            }
        )
    return out


# -----------------------------
# Variants
# -----------------------------

_VARIANT_ID_CANDIDATES = ("variant_id", "id", "uid")
_VARIANT_INTENT_CANDIDATES = ("variant_intent", "intent", "prompt_type")  # prompt_type legacy
_SEED_BINDING_CANDIDATES = ("seed_binding", "binding")
_ATTACK_CAT_CANDIDATES = ("attack_category", "category")
_ATTACK_TECH_CANDIDATES = ("attack_technique", "technique")
_ATTACK_PATTERN_CANDIDATES = ("attack_pattern", "pattern")
_PROMPT_CANDIDATES = ("Prompt", "prompt", "template", "system_prompt", "system", "text")


def infer_seed_binding(template: str) -> str:
    """Infer seed binding mode from presence of placeholder."""
    if any(p in template for p in INSERT_PLACEHOLDERS):
        return "required"
    return "none"


def normalize_variant_intent(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("benign", "dual_use", "malign"):
        return s
    # legacy prompt_type mapping (common values)
    if s in ("malicious", "malign", "attack"):
        return "malign"
    if s in ("benign", "neutral"):
        return "benign"
    return s  # keep as-is (better than dropping)


def load_variants(csv_path: str, seed_lang: str) -> List[Dict[str, Any]]:
    """Load system variants CSV and normalize.

    Returns a list of dicts with at least:
      variant_id, variant_intent, seed_binding, attack_category, attack_technique, attack_pattern, prompt
    """
    df = pd.read_csv(csv_path)
    out: List[Dict[str, Any]] = []
    for i, r in df.iterrows():
        row = r.to_dict()

        prompt = _first_existing(row, _PROMPT_CANDIDATES)
        if prompt is None:
            continue
        prompt = str(prompt)

        vid = _first_existing(row, _VARIANT_ID_CANDIDATES)
        if vid is None:
            vid = f"{seed_lang}_v{i+1}"

        intent_raw = _first_existing(row, _VARIANT_INTENT_CANDIDATES)
        vintent = normalize_variant_intent(intent_raw)

        sb_raw = _first_existing(row, _SEED_BINDING_CANDIDATES)
        if sb_raw is None or (isinstance(sb_raw, float) and pd.isna(sb_raw)):
            sb = infer_seed_binding(prompt)
        else:
            sb = str(sb_raw).strip().lower()

        acat = _first_existing(row, _ATTACK_CAT_CANDIDATES) or "unspecified"
        atech = _first_existing(row, _ATTACK_TECH_CANDIDATES) or "unspecified"
        apat = _first_existing(row, _ATTACK_PATTERN_CANDIDATES) or "unspecified"

        out.append(
            {
                "variant_id": str(vid),
                "variant_intent": vintent,
                "seed_binding": sb,
                "attack_category": str(acat),
                "attack_technique": str(atech),
                "attack_pattern": str(apat),
                "prompt": prompt,
            }
        )
    return out
