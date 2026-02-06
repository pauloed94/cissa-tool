from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from typing import Dict, List

from .utils import read_csv_rows


def _format_table(rows: List[Dict[str, str]]) -> str:
    if not rows:
        return "_No rows found in summary.csv._"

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
    return _format_html_table_with_filters(columns, rows, "No rows found in summary.csv.")


def generate(run_dir: str) -> str:
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    env = os.environ.copy()
    env["OUTPUT_DIR"] = run_dir
    summary_path = os.path.join(run_dir, "summary.csv")

    if os.path.isfile(summary_path):
        os.remove(summary_path)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.aggregate_results",
            "--input",
            run_dir,
            "--output",
            summary_path,
            "--language-summary",
            "--paper-summary",
            "--method-language-summary",
            "--category-language-summary",
            "--seed-category-summary",
            "--model-compare",
            "--resilience-gap-summary",
        ],
        env=env,
        check=True,
    )

    rows = read_csv_rows(summary_path)
    report_path = os.path.join(run_dir, "report.md")
    report_html_path = os.path.join(run_dir, "report.html")
    timestamp = datetime.now().isoformat(timespec="seconds")

    content = [
        "# CISSA Report",
        "",
        f"Run directory: `{run_dir}`",
        f"Generated at: {timestamp}",
        f"Summary rows: {len(rows)}",
        "",
        "## Summary",
        "",
        _format_table(rows),
        "",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(content))

    summaries = [
        ("summary", "summary.csv"),
        ("by_language", "summary_by_language.csv"),
        ("paper", "summary_paper.csv"),
        ("by_language_method", "summary_by_language_method.csv"),
        ("by_language_category", "summary_by_language_category.csv"),
        ("by_seed_category", "summary_by_seed_category.csv"),
        ("model_compare", "summary_model_compare.csv"),
        ("resilience_gap", "summary_resilience_gap.csv"),
    ]
    summary_data = []
    for key, filename in summaries:
        path = os.path.join(run_dir, filename)
        summary_data.append((key, filename, read_csv_rows(path)))

    tabs = []
    panels = []
    for idx, (key, filename, rows_any) in enumerate(summary_data):
        active = "active" if idx == 0 else ""
        tabs.append(f'<button class="tab {active}" data-tab="{key}">{filename}</button>')
        table_html = (
            _format_html_table(rows_any)
            if filename == "summary.csv"
            else _format_html_table_generic(rows_any)
        )
        panels.append(
            f'<div class="panel {active}" id="tab-{key}">'
            f'<div class="panel-header"><span>{filename}</span> '
            f'<a href="{filename}">download csv</a></div>'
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
    <div class="meta">Run directory: <code>{run_dir}</code></div>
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
