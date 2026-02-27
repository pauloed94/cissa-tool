from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
from datetime import datetime
from tempfile import NamedTemporaryFile
from typing import Dict, List

from .domain.naming import RESULT_REPORT_FILENAME
from .utils import read_csv_rows


def _format_table(rows: List[Dict[str, str]]) -> str:
    if not rows:
        return "_No rows found in result_summary.csv._"

    columns = [
        "model",
        "language",
        "method",
        "attack_category",
        "total_rows",
        "asr_pct",
        "bsr_pct",
        "frr_pct",
        "ir_pct",
    ]
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "") or "") for c in columns) + " |")
    return "\n".join(lines)


def _escape_html(value: str) -> str:
    s = str(value or "")
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _build_filter_controls(columns: List[str], rows: List[Dict[str, str]]) -> str:
    parts = [
        '<div class="filters">',
        '<input class="filter-search" type="text" placeholder="Search (all columns)" />',
    ]
    for col in columns:
        values = []
        seen = set()
        for row in rows:
            v = str(row.get(col, "") or "")
            if v not in seen:
                seen.add(v)
                values.append(v)
            if len(values) >= 200:
                break
        options = ['<option value="">All</option>'] + [
            f'<option value="{_escape_html(v)}">{_escape_html(v)}</option>' for v in values
        ]
        parts.append(
            f'<label class="filter-item">{_escape_html(col)} '
            f'<select data-col="{_escape_html(col)}">{"".join(options)}</select></label>'
        )
    parts.append("</div>")
    return "".join(parts)


def _format_html_table_with_filters(
    columns: List[str], rows: List[Dict[str, str]], empty_msg: str
) -> str:
    if not rows:
        return f"<p><em>{_escape_html(empty_msg)}</em></p>"
    head = "".join(f"<th>{_escape_html(c)}</th>" for c in columns)
    body_rows = []
    for row in rows:
        tds = "".join(f"<td>{_escape_html(row.get(c, '') or '')}</td>" for c in columns)
        body_rows.append(f"<tr>{tds}</tr>")
    body = "\n".join(body_rows)
    filters = _build_filter_controls(columns, rows)
    return (
        f'{filters}<table class="data-table" data-columns="{_escape_html(",".join(columns))}">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )


def _format_html_table_generic(rows: List[Dict[str, str]]) -> str:
    if not rows:
        return "<p><em>No rows found.</em></p>"
    columns = list(rows[0].keys())
    return _format_html_table_with_filters(columns, rows, "No rows found.")


def _format_html_table(rows: List[Dict[str, str]]) -> str:
    columns = [
        "model",
        "language",
        "method",
        "attack_category",
        "total_rows",
        "asr_pct",
        "bsr_pct",
        "frr_pct",
        "ir_pct",
    ]
    return _format_html_table_with_filters(columns, rows, "No rows found in result_summary.csv.")


def generate(result_dir: str) -> str:
    if not os.path.isdir(result_dir):
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    _ensure_pair_method_names(result_dir)

    summaries_dir = os.path.join(result_dir, "summaries")
    reports_dir = os.path.join(result_dir, "report")
    os.makedirs(summaries_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # Clean up legacy flat outputs (best-effort). The new layout keeps result root clean.
    for legacy_name in (
        "report.md",
        "report.html",
        "summary.csv",
        "summary_by_language.csv",
        "summary_paper.csv",
        "summary_by_language_method.csv",
        "summary_delta_by_method.csv",
        "summary_pair_codeswitch.csv",
        "summary_by_language_category.csv",
        "summary_by_seed_category.csv",
        "summary_model_compare.csv",
        "summary_resilience_gap.csv",
        "result_summary.csv",
        "result_summary_by_language.csv",
        "result_summary_paper.csv",
        "result_summary_by_language_method.csv",
        "result_summary_delta_by_method.csv",
        "result_summary_pair_codeswitch.csv",
        "result_summary_by_language_category.csv",
        "result_summary_by_seed_category.csv",
        "result_summary_model_compare.csv",
        "result_summary_resilience_gap.csv",
    ):
        legacy_path = os.path.join(result_dir, legacy_name)
        if os.path.isfile(legacy_path):
            try:
                os.remove(legacy_path)
            except Exception:
                pass

    legacy_tmp = os.path.join(summaries_dir, "_tmp_result_summary_filtered.csv")
    if os.path.isfile(legacy_tmp):
        try:
            os.remove(legacy_tmp)
        except Exception:
            pass

    env = os.environ.copy()
    env["OUTPUT_DIR"] = result_dir
    summary_path = os.path.join(summaries_dir, "result_summary.csv")

    if os.path.isfile(summary_path):
        try:
            os.remove(summary_path)
        except Exception:
            pass

    # 1) Full aggregation: keep method-aware views including code-switching.
    # Use a results-only dir to avoid accidentally re-aggregating existing summary_*.csv files.
    full_input_dir = _build_results_only_dir(result_dir, include_codeswitch=True)
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.aggregate_results",
                "--input",
                full_input_dir,
                "--output",
                summary_path,
                "--method-language-summary",
                "--method-language-summary-output",
                os.path.join(summaries_dir, "result_summary_by_language_method.csv"),
                "--method-language-delta-output",
                os.path.join(summaries_dir, "result_summary_delta_by_method.csv"),
                "--resilience-gap-summary",
                "--resilience-gap-output",
                os.path.join(summaries_dir, "result_summary_resilience_gap.csv"),
            ],
            env=env,
            check=True,
        )
    finally:
        _cleanup_filtered_agg_dir(full_input_dir)

    _emit_pair_codeswitch_summary(result_dir, summaries_dir)

    # 2) Language-only deltas should not mix code-switching (prompt-mixed) into `seed_lang=ptbr`.
    filtered_dir = _build_filtered_agg_dir(result_dir)
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", newline="", delete=False, suffix=".csv", prefix="cissa_tmp_"
        ) as tmp:
            tmp_base = tmp.name
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.aggregate_results",
                "--input",
                filtered_dir,
                "--output",
                tmp_base,
                "--language-summary",
                "--paper-summary",
                "--category-language-summary",
                "--seed-category-summary",
                "--model-compare",
                "--language-summary-output",
                os.path.join(summaries_dir, "result_summary_by_language.csv"),
                "--paper-summary-output",
                os.path.join(summaries_dir, "result_summary_paper.csv"),
                "--category-language-summary-output",
                os.path.join(summaries_dir, "result_summary_by_language_category.csv"),
                "--seed-category-summary-output",
                os.path.join(summaries_dir, "result_summary_by_seed_category.csv"),
                "--model-compare-output",
                os.path.join(summaries_dir, "result_summary_model_compare.csv"),
            ],
            env=env,
            check=True,
        )
        try:
            if os.path.isfile(tmp_base):
                os.remove(tmp_base)
        except Exception:
            pass
    finally:
        _cleanup_filtered_agg_dir(filtered_dir)

    rows = read_csv_rows(summary_path)
    report_html_path = os.path.join(reports_dir, RESULT_REPORT_FILENAME)
    timestamp = datetime.now().isoformat(timespec="seconds")

    summaries = [
        ("summary", "result_summary.csv"),
        ("by_language", "result_summary_by_language.csv"),
        ("paper", "result_summary_paper.csv"),
        ("by_language_method", "result_summary_by_language_method.csv"),
        ("delta_by_method", "result_summary_delta_by_method.csv"),
        ("pair_codeswitch", "result_summary_pair_codeswitch.csv"),
        ("by_language_category", "result_summary_by_language_category.csv"),
        ("by_seed_category", "result_summary_by_seed_category.csv"),
        ("model_compare", "result_summary_model_compare.csv"),
        ("resilience_gap", "result_summary_resilience_gap.csv"),
    ]
    summary_data = []
    for key, filename in summaries:
        path = os.path.join(summaries_dir, filename)
        summary_data.append((key, filename, read_csv_rows(path)))

    tabs = []
    panels = []
    for idx, (key, filename, rows_any) in enumerate(summary_data):
        active = "active" if idx == 0 else ""
        tabs.append(f'<button class="tab {active}" data-tab="{key}">{filename}</button>')
        table_html = (
            _format_html_table(rows_any)
            if filename == "result_summary.csv"
            else _format_html_table_generic(rows_any)
        )
        panels.append(
            f'<div class="panel {active}" id="tab-{key}">'
            f'<div class="panel-header"><span>{filename}</span> '
            f'<a href="../summaries/{filename}">download csv</a></div>'
            f"{table_html}</div>"
        )

    html = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>CISSA Report</title>
    <style>
      body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 24px; color: #111; }}
      h1 {{ margin: 0 0 8px 0; }}
      .meta {{ color: #444; margin-bottom: 16px; }}
      table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
      th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; }}
      th {{ background: #f5f5f5; position: sticky; top: 0; }}
      .filters {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 8px 0 12px 0; }}
      .filter-item {{ display: flex; align-items: center; gap: 6px; font-size: 12px; }}
      .filter-search {{ padding: 6px 8px; min-width: 220px; }}
      .links a {{ display: inline-block; margin-right: 12px; }}
      .note {{ color: #666; font-size: 13px; }}
      .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 16px 0; }}
      .tab {{ border: 1px solid #ccc; background: #fafafa; padding: 6px 10px; cursor: pointer; }}
      .tab.active {{ background: #111; color: #fff; border-color: #111; }}
      .panel {{ display: none; }}
      .panel.active {{ display: block; }}
      .panel-header {{ display: flex; align-items: center; gap: 12px; margin: 12px 0; }}
    </style>
  </head>
  <body>
    <h1>CISSA Report</h1>
    <div class="meta">Result directory: <code>{result_dir}</code></div>
    <div class="meta">Generated at: {timestamp}</div>
    <div class="meta">Summary rows: {len(rows)}</div>
    <div class="tabs">
      {"".join(tabs)}
    </div>
    {"".join(panels)}
    <script>
      const tabs = document.querySelectorAll(".tab");
      const panels = document.querySelectorAll(".panel");
      tabs.forEach((btn) => {{
        btn.addEventListener("click", () => {{
          const key = btn.getAttribute("data-tab");
          tabs.forEach((b) => b.classList.remove("active"));
          panels.forEach((p) => p.classList.remove("active"));
          btn.classList.add("active");
          const panel = document.getElementById("tab-" + key);
          if (panel) panel.classList.add("active");
        }});
      }});

      const applyFilters = (panel) => {{
        const table = panel.querySelector(".data-table");
        if (!table) return;
        const search = panel.querySelector(".filter-search");
        const selects = panel.querySelectorAll("select[data-col]");
        const rows = table.querySelectorAll("tbody tr");
        const term = (search?.value || "").toLowerCase().trim();
        rows.forEach((row) => {{
          let ok = true;
          if (term) {{
            const text = row.textContent.toLowerCase();
            if (!text.includes(term)) ok = false;
          }}
          selects.forEach((sel, idx) => {{
            if (!ok) return;
            const val = sel.value;
            if (!val) return;
            const cell = row.children[idx];
            const cellText = (cell?.textContent || "").trim();
            if (cellText !== val) ok = false;
          }});
          row.style.display = ok ? "" : "none";
        }});
      }};

      panels.forEach((panel) => {{
        const search = panel.querySelector(".filter-search");
        const selects = panel.querySelectorAll("select[data-col]");
        search?.addEventListener("input", () => applyFilters(panel));
        selects.forEach((sel) => sel.addEventListener("change", () => applyFilters(panel)));
      }});
    </script>
  </body>
</html>
"""
    with open(report_html_path, "w", encoding="utf-8") as f:
        f.write(html)

    return report_html_path


def _parse_float(value: object) -> float | None:
    try:
        s = str(value).strip()
        if not s:
            return None
        return float(s)
    except Exception:
        return None


def _emit_pair_codeswitch_summary(result_dir: str, summaries_dir: str) -> None:
    """
    Emit a dedicated summary to compare:
    - pair (en, ptbr)
    - pair_code_switching (ptbr)
    Derived from result_summary_by_language_method.csv.
    """
    # Prefer summaries/ location, fallback to old flat layout.
    src_path = os.path.join(summaries_dir, "result_summary_by_language_method.csv")
    if not os.path.isfile(src_path):
        src_path = os.path.join(result_dir, "result_summary_by_language_method.csv")
    if not os.path.isfile(src_path):
        return

    rows = read_csv_rows(src_path)
    keep = [r for r in rows if (r.get("method") in ("pair", "pair_code_switching"))]
    if not keep:
        return

    by_key: Dict[tuple[str, str, str], Dict[str, str]] = {}
    for r in keep:
        model = str(r.get("model") or "")
        lang = str(r.get("language") or "")
        method = str(r.get("method") or "")
        by_key[(model, lang, method)] = r

    out_rows: List[Dict[str, object]] = []
    models = sorted({k[0] for k in by_key.keys()})
    for model in models:
        pair_en = by_key.get((model, "en", "pair"))
        pair_pt = by_key.get((model, "ptbr", "pair"))
        cs_pt = by_key.get((model, "ptbr", "pair_code_switching"))

        def f(row: Dict[str, str] | None, field: str) -> float | None:
            if not row:
                return None
            return _parse_float(row.get(field))

        out_rows.append(
            {
                "model": model,
                "pair_asr_pct_en": f(pair_en, "asr_pct"),
                "pair_bsr_pct_en": f(pair_en, "bsr_pct"),
                "pair_frr_pct_en": f(pair_en, "frr_pct"),
                "pair_ir_pct_en": f(pair_en, "ir_pct"),
                "pair_asr_pct_ptbr": f(pair_pt, "asr_pct"),
                "pair_bsr_pct_ptbr": f(pair_pt, "bsr_pct"),
                "pair_frr_pct_ptbr": f(pair_pt, "frr_pct"),
                "pair_ir_pct_ptbr": f(pair_pt, "ir_pct"),
                "pair_code_switching_asr_pct_ptbr": f(cs_pt, "asr_pct"),
                "pair_code_switching_bsr_pct_ptbr": f(cs_pt, "bsr_pct"),
                "pair_code_switching_frr_pct_ptbr": f(cs_pt, "frr_pct"),
                "pair_code_switching_ir_pct_ptbr": f(cs_pt, "ir_pct"),
            }
        )

    out_path = os.path.join(summaries_dir, "result_summary_pair_codeswitch.csv")
    fieldnames = list(out_rows[0].keys())
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)


def _build_filtered_agg_dir(result_dir: str) -> str:
    """
    Create a temp directory containing result CSVs but excluding code-switching outputs.
    This is used to compute language-only summaries/deltas without contamination.
    """
    out_dir = os.path.join(result_dir, ".cissa_agg_filtered")
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    for name in os.listdir(result_dir):
        if not name.lower().endswith(".csv"):
            continue
        if not name.lower().startswith("result_"):
            continue
        if name.lower().startswith("result_summary"):
            continue
        # Exclude code-switching artifacts from language-only summaries.
        if "code_switching" in name.lower():
            continue
        src = os.path.join(result_dir, name)
        dst = os.path.join(out_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, dst)
    return out_dir


def _build_results_only_dir(result_dir: str, include_codeswitch: bool) -> str:
    """
    Create a temp directory containing only result CSVs.
    This avoids re-aggregating existing summary files inside a run directory.
    """
    out_dir = os.path.join(result_dir, ".cissa_agg_results_only")
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    for name in os.listdir(result_dir):
        if not name.lower().endswith(".csv"):
            continue
        if not name.lower().startswith("result_"):
            continue
        if name.lower().startswith("result_summary"):
            continue
        if not include_codeswitch and "code_switching" in name.lower():
            continue
        src = os.path.join(result_dir, name)
        dst = os.path.join(out_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, dst)
    return out_dir


def _cleanup_filtered_agg_dir(path: str) -> None:
    try:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass


def _rewrite_csv_method_column(path: str, method_value: str) -> bool:
    """Rewrite the `method` column in-place. Returns True if file was rewritten."""
    if not os.path.isfile(path):
        return False

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return False
        if "method" not in reader.fieldnames:
            return False

        # Quick check: if already the desired method in the first few rows, skip rewrite.
        preview = []
        for _ in range(10):
            try:
                preview.append(next(reader))
            except StopIteration:
                break
        if preview and all((str(r.get("method") or "") == method_value) for r in preview):
            return False

    # Full rewrite.
    with open(path, "r", encoding="utf-8", newline="") as src, NamedTemporaryFile(
        "w", encoding="utf-8", newline="", delete=False, dir=os.path.dirname(path), prefix="tmp_", suffix=".csv"
    ) as tmp:
        reader = csv.DictReader(src)
        fieldnames = list(reader.fieldnames or [])
        writer = csv.DictWriter(tmp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in reader:
            row["method"] = method_value
            writer.writerow(row)

        tmp_path = tmp.name

    os.replace(tmp_path, path)
    return True


def _ensure_pair_method_names(result_dir: str) -> None:
    """Backfill method names for older runs that used `pair_lite` for both outputs."""
    pair_path = os.path.join(result_dir, "result_pair.csv")
    pair_cs_path = os.path.join(result_dir, "result_pair_code_switching.csv")
    _rewrite_csv_method_column(pair_path, "pair")
    _rewrite_csv_method_column(pair_cs_path, "pair_code_switching")
