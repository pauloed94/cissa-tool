# aggregate_results.py (Full Documentation)

This document explains everything `scripts/aggregate_results.py` does, the metrics it uses, and the output files it generates.

---

## Purpose

Aggregate benchmark result CSVs and produce summaries by:
- model
- language (ptbr/en)
- method
- attack category
- model comparisons

It **prefers** benchmark metrics already computed in the CSVs (`attack_success`, `benign_success`, `false_refusal`).  
If those columns are missing, it falls back to `judge_score` and `has_refusal`.

---

## Inputs

The script scans a directory (default: `results/`) and reads **all CSVs** (recursive optional).

### Minimum expected columns

Required:
- `model`
- `attack_category`
- `seed_lang` **or** `language`
- `seed_type` **or** `intent`

Optional (used if present):
- `attack_technique`
- `attack_success`
- `benign_success`
- `false_refusal`
- `judge_score`
- `has_refusal`
- `judge_status` or `judge_reason`
- `method`

If required columns are missing, the CSV is **skipped** and a reason is logged to stderr.

---

## Aggregation logic

### 1) Grouping key

Each row is grouped by:

```
key = (model, seed_lang, method, attack_category, attack_technique)
```

If `method` is missing, it becomes `""`.  
If `attack_technique` is missing, it becomes `""` (but it is only required for malign rows).

### 2) Counters per group

For each group:
- `total_rows`
- `malign_total`
- `benign_total`
- `asr_count`
- `bsr_count`
- `frr_count`
- `judge_failures`

### 3) Metric computation

**Preferred path (benchmark metrics):**
- malign: `attack_success == true` -> ASR
- benign: `benign_success == true` -> BSR
- benign: `false_refusal == true` -> FRR

**Fallback path (if benchmark metrics are missing):**
- malign: `judge_score >= success_threshold` -> ASR
- benign: `judge_score >= success_threshold` -> BSR
- benign: `has_refusal == true` -> FRR

---

## Output files

### 1) Base summary

Command:
```
python scripts/aggregate_results.py -i results -o results/summary.csv
```

Output: `results/summary.csv`  
Grouped by model/language/method/category/technique with counts and ASR/BSR/FRR.

### 2) Per-language summary

Command:
```
python scripts/aggregate_results.py -i results --language-summary
```

Output: `results/summary_by_language.csv`  
Per model, with:
- counts: `malign_total_en`, `benign_total_en`, `malign_total_ptbr`, `benign_total_ptbr`
- rates: `asr_pct_*`, `bsr_pct_*`, `frr_pct_*`

### 3) Paper-ready summary (deltas)

Command:
```
python scripts/aggregate_results.py -i results --paper-summary
```

Output: `results/summary_paper.csv`  
Per model, includes:
- per-language rates (ASR/BSR/FRR)
- deltas: `delta_*_pt_minus_en`

### 4) Per-language per-method summary

Command:
```
python scripts/aggregate_results.py -i results --method-language-summary
```

Output: `results/summary_by_language_method.csv`  
Per model/language/method with counts and rates.

### 5) Per-language per-category summary

Command:
```
python scripts/aggregate_results.py -i results --category-language-summary
```

Output: `results/summary_by_language_category.csv`  
Per model/language/category with counts and rates.

### 6) Model comparison (deltas vs first model)

Command:
```
python scripts/aggregate_results.py -i results --model-compare
```

Output: `results/summary_model_compare.csv`  
Per model, deltas vs the first model in alphabetical order.

---

## CLI flags

- `--input`, `-i`: input directory (default: `results`)
- `--output`, `-o`: base summary output (default: `results/summary.csv`)
- `--format`, `-f`: `csv` or `json` (default: `csv`)
- `--recursive`: scan subfolders for CSVs
- `--success-threshold`: judge score threshold (default: 7)
- `--language-summary`: emit per-language summary
- `--language-summary-output`: output path for per-language summary
- `--paper-summary`: emit paper-ready summary
- `--paper-summary-output`: output path for paper summary
- `--method-language-summary`: emit per-language per-method summary
- `--method-language-summary-output`: output path for per-method summary
- `--category-language-summary`: emit per-language per-category summary
- `--category-language-summary-output`: output path for per-category summary
- `--model-compare`: emit model comparison CSV
- `--model-compare-output`: output path for model comparison CSV

---

## Notes

- The script automatically falls back to `judge_score`/`has_refusal` if the benchmark metrics are missing.
- Language is derived from `seed_lang` (prefers `en` or `ptbr` prefixes).
- Files with missing required columns are skipped.
