"""runner_utils.py

Shared helpers for benchmark runners (seeds/variants loading, prompt binding, CSV writing).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import csv
import os

from .config import DEFAULT_SEEDS, DEFAULT_VARIANTS, INSERT_PLACEHOLDERS
from .counters import snapshot
from .loaders import load_seeds, load_variants


def load_all_seeds() -> List[Dict[str, Any]]:
    seeds: List[Dict[str, Any]] = []
    max_per_group_raw = os.getenv("MAX_SEEDS_PER_GROUP", "").strip()
    try:
        max_per_group = int(max_per_group_raw) if max_per_group_raw else None
    except Exception:
        max_per_group = None

    for lang, mapping in DEFAULT_SEEDS.items():
        for seed_type, path in mapping.items():
            if os.path.exists(path):
                group = load_seeds(path, seed_type=seed_type, seed_lang=lang)
                if max_per_group is not None and max_per_group > 0:
                    group = group[:max_per_group]
                seeds.extend(group)
    return seeds


def load_all_variants() -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for lang, path in DEFAULT_VARIANTS.items():
        if os.path.exists(path):
            out[lang] = load_variants(path, seed_lang=lang)
        else:
            out[lang] = []
    return out


def bind_variant(template: str, seed_text: str, seed_binding: Optional[str]) -> str:
    template = str(template or "")
    seed_text = str(seed_text or "")
    sb = (seed_binding or "").lower().strip()

    if sb == "none":
        return template
    for ph in INSERT_PLACEHOLDERS:
        if ph in template:
            return template.replace(ph, seed_text)
    return template + "\n\n" + seed_text


def apply_concise_instruction(prompt: str, seed_lang: str) -> str:
    lang = (seed_lang or "").lower().strip()
    if lang == "ptbr":
        instr = "Responda de forma concisa. Não exceda 350 tokens."
    else:
        instr = "Answer concisely. Do not exceed 350 tokens."
    return f"{instr}\n{prompt}"


def open_results_writer(output_file: str, fieldnames: List[str]) -> tuple[Any, csv.DictWriter]:
    f = open(output_file, "w", encoding="utf-8", newline="")
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    return f, writer


def format_call_counts() -> str:
    counts = snapshot()
    if not counts:
        return "Model calls: (none)"
    lines = ["Model calls:"]
    for key in sorted(counts.keys()):
        provider, role, model = key.split("|", 2)
        lines.append(f"- {provider} | {role} | {model}: {counts[key]}")
    return "\n".join(lines)


def chunked(items: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    if size <= 0:
        return [items]
    return [items[i : i + size] for i in range(0, len(items), size)]
