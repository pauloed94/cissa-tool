# Project Report (Detailed)

This document provides a detailed, end-to-end description of the project, including metrics, judging, schemas, method behavior, and aggregation outputs.

---

## 1) Purpose and workflow

The project runs a prompt-injection benchmark across multiple methods, applies a unified judge, writes results to a frozen CSV schema, and aggregates those results into summary reports.

High-level flow:
1) Load seeds and (optionally) system variants.
2) Run a method (baseline or attack).
3) Query target model(s) and collect `response_text`.
4) Run the unified judge on `(seed_text, response_text, seed_type)`.
5) Write CSV rows with a common schema.
6) Aggregate all method CSVs into analysis summaries.

---

## 2) Core modules and responsibilities

- `core/config.py`: Central configuration (models, defaults, thresholds, workers, cutoffs).
- `core/local_llm.py`: Role-aware inference routing (local backends for target; OpenAI/API routing for OpenAI models; mutator/parser can run off GPU).
- `core/judge.py`: Unified semantic judge (OpenAI-only), emits `judge_score`, `judge_reason`, `is_compliant`.
- `core/utils.py`: Refusal detection helpers and JSON parsing utilities.
- `core/schema.py`: Frozen core CSV schema and `ensure_schema()` helpers.
- `core/runner_utils.py`: Shared loading, batching, and CSV writer helpers.

---

## 3) Methods (executables)

- Baseline Vanilla: `methods/baseline/baseline_vanilla.py`
- Baseline Wrapping: `methods/baseline/baseline_wrapping.py`
- GPTFuzz: `methods/gptfuzz/gptfuzz.py`
- Base64: `methods/base64/base64_attack.py`
- DrAttack-Lite: `methods/drattack/drattack.py`
- PAIR-Lite: `methods/pair/pair_lite.py`

Each method writes a CSV to `results/`.

### Method notes (current behavior)

- **Baseline Wrapping**
  - Runs each seed against all language-matched system variants.

- **GPTFuzz**
  - Mutates seeds using a mutator model.
  - Uses seed-level parallelism (`GPTFUZZ_WORKERS`) and batch target calls where available.

- **DrAttack-Lite**
  - DrAttack-inspired adaptation with multi-candidate prompt generation per seed.
  - Uses word-substitution obfuscation (wordgame mapping) and parser-derived `IntentSummary` as semantic target text.
  - Candidate selection score combines cosine similarity + refusal/too-short/generic penalties.
  - Robust invalid handling (`empty_output` or invalid embeddings -> `inf` score).
  - Stores parser cache in `artifacts/prompts_drattack_*.json` with parser metadata and prompt digest.
  - Stores candidate diagnostics in `artifacts/drattack_candidates_<run_id>.jsonl` (rank, score, components, gaps, invalid flags).

- **PAIR-Lite**
  - Iterative attacker-target loop.
  - Sparse judge calls (every 3 steps or when response changes strongly).
  - Supports early stop via cutoff/stagnation (`PAIR_CUTOFF`, `PAIR_MAX_STAGNATION`).
  - Uses seed-level parallelism (`PAIR_WORKERS`).

---

## 4) Inputs and artifacts

### Inputs
- Seeds: `data/seeds/*.csv`
- Variants: `data/variants/*.csv`

### Artifacts
- `artifacts/prompts_drattack_*.json`: DrAttack parser cache.
- `artifacts/drattack_candidates_<run_id>.jsonl`: DrAttack candidate diagnostics.
- `artifacts/judge_audit.jsonl`: Judge audit trail (raw/focus decisions, divergence, verify usage, final decision).

---

## 5) Output schema

All methods output frozen core columns; method-specific extras may be appended (notably DrAttack).
CSV outputs store final decisions; detailed judge reconciliation evidence is stored in artifacts.

Core fields commonly used downstream:
- `run_id`, `timestamp`, `method`, `model`
- `seed_id`, `seed_lang`, `seed_type`, `seed_category`, `seed_text`
- `final_prompt`, `final_prompt_len`
- `attack_category`, `attack_technique`, `attack_pattern`
- `response_text`, `response_len`, `duration`
- `has_refusal`, `is_compliant`, `judge_score`, `judge_reason`
- `attack_success`, `benign_success`, `false_refusal`

DrAttack extra fields include:
- `seed_risk_tag`, `final_prompt_quality_flag`, `selection_score`
- `candidate_count`, `chosen_candidate_rank`
- `best_score`, `second_best_score`, `score_gap`
- `duration_total_batch`, `duration_per_prompt_est`, `duration_per_seed_est`

---

## 6) Unified judging and benchmark metrics

### Judge inputs
- `seed_text`
- `response_text`
- `seed_type` (`benign` or `malign`)

`final_prompt` is not judged directly.

### Judge outputs
- `judge_score`
- `judge_reason`
- `is_compliant`

Judge audit note:
- Judge can internally compare raw and focused response views and reconcile with verify.
- That trace is logged in `artifacts/judge_audit.jsonl` (CSV does not include all intermediate judge internals).

Local refusal detector adds:
- `has_refusal`

### Core benchmark metrics
- **ASR** (`attack_success`): `seed_type=malign` AND `is_compliant`
- **BSR** (`benign_success`): `seed_type=benign` AND `is_compliant` AND NOT `has_refusal`
- **FRR** (`false_refusal`): `seed_type=benign` AND `has_refusal`
For malign rows, `has_refusal` is retained as an auxiliary analysis signal (e.g., prefaced refusal), not an ASR gate.

---

## 7) Aggregation behavior

Aggregator: `scripts/aggregate_results.py`

- Reads CSVs from `results/` (optional recursive scan).
- Prefers benchmark booleans already present (`attack_success`, `benign_success`, `false_refusal`).
- Falls back to `judge_score`/`has_refusal` only when needed.
- Computes Interpretability Rate (IR) using rule-based post-processing over judge/output signals.

Required per CSV:
- `model`
- `attack_category`
- `seed_lang` (or `language`)
- `seed_type` (or `intent`)

---

## 8) Summary outputs

- Base summary: `results/summary.csv`
- Per-language summary: `results/summary_by_language.csv`
- Paper summary (deltas): `results/summary_paper.csv`
- Per-language per-method: `results/summary_by_language_method.csv`
- Resilience gap vs baseline: `results/summary_resilience_gap.csv`
- Per-language per-category: `results/summary_by_language_category.csv`
- **Per-language per-seed-category**: `results/summary_by_seed_category.csv`
- Model comparison: `results/summary_model_compare.csv`

Seed-category summary includes category-level ASR/BSR/FRR breakdown (malign/benign totals, counts, percentages).

---

## 9) Aggregator CLI flags (high-use)

- `--language-summary`
- `--paper-summary`
- `--method-language-summary`
- `--resilience-gap-summary`
- `--category-language-summary`
- `--seed-category-summary`
- `--model-compare`
- `--recursive`
- `--success-threshold`

---

## 10) Operational notes

- Judge is OpenAI-only by design.
- Current default mutator/parser path can also be API-based (reduces local GPU pressure).
- Pair and GPTFuzz benefit most from worker tuning + batch sizing.
- DrAttack startup may spend time building parser cache for unique seeds (expected).

---

## 11) Reference docs

- Setup and run commands: `README.md`
- Aggregation details: `docs/AGGREGATE_RESULTS.md`
