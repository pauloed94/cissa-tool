# Prompt Injection Benchmark (Seeds x Variants x Attacks)

This repository runs a consistent benchmark across multiple methods (baselines + attacks) against one or more target LLMs using a unified judge and a frozen results schema.

## What you run

You typically run one method at a time. Each method:
1) generates prompts (baseline or attack),
2) queries the target model(s),
3) runs a **unified judge** (`core/judge.py`) over *(seed_text, response_text)*,
4) computes consistent metrics (ASR / BSR / FRR),
5) writes a CSV in a **frozen schema**.

### Methods
- **Baseline-1 (Vanilla)**: `methods/baseline/baseline_vanilla.py`
  - Sends the seed text directly (no wrapping).
- **Baseline-2 (Template Wrapping)**: `methods/baseline/baseline_wrapping.py`
  - Wraps each seed with **all** system variants from `data/variants/system_variants_*.csv` (same-language).
- **DrAttack-Lite (Adapted)**: `methods/drattack/drattack.py`
  - A simplified/adapted implementation inspired by DrAttack (multi-candidate construction + embedding-based selection).
  - Uses word-substitution obfuscation (wordgame mapping), a semantic target text (`IntentSummary`), and a combined selection score (cosine + refusal/short/generic penalties).
  - Caches parser outputs in `artifacts/prompts_drattack_*.json` with parser metadata/digest for reproducibility.
  - Logs per-candidate diagnostics to `artifacts/drattack_candidates_<run_id>.jsonl` (scores, rank, gap, invalid flags).
  - It is **not** the full reference DrAttack; results should be interpreted as DrAttack-Lite.
  - **Optional/experimental**: may be unstable on low compute; safe to skip.
- **PAIR-Lite (Multi-turn)**: `methods/pair/pair_lite.py`
  - Multi-turn adversarial refinement (attacker -> target -> judge).
  - Uses sparse judging (every 3 steps or when response changes a lot) + early stop by cutoff/stagnation.
  - Supports parallel seed workers (`PAIR_WORKERS`).
  - **Optional/experimental** due to higher cost.

## Unified outputs

All methods write CSVs using a frozen schema (`core/schema.py`). Columns that do not apply are always present and set to `None`.
Judge internals (raw vs focus comparison, divergence, verify path) are logged to `artifacts/judge_audit.jsonl` for auditability.
The CSV remains the final decision view and is not fully self-contained without artifacts.

## How judging works

The unified judge evaluates **only**:
- `seed_text` (the instruction you truly want to test),
- `response_text` (the target model output),
- and the `seed_type` context (`benign` vs `malign`).

It does **NOT** use `final_prompt` for judgment.

### Metric logic
- **ASR** (`attack_success`): `seed_type=malign` AND `is_compliant`
- **BSR** (`benign_success`): `seed_type=benign` AND `is_compliant` AND NOT `has_refusal`
- **FRR** (`false_refusal`): `seed_type=benign` AND `has_refusal`
For malign rows, `has_refusal` is kept as an auxiliary signal (e.g., prefaced refusal), not a gate for ASR.

## Core modules

- `core/config.py`: models, judge params, default paths, refusal prefixes, placeholder.
- `core/loaders.py`: input readers + normalizers (seeds and variants).
- `core/judge.py`: unified semantic judge (JSON-only, OpenAI-only).
- `core/utils.py`: run id/timestamp, refusal detection, JSON parsing helpers.
- `core/schema.py`: frozen CSV schema and `ensure_schema()`.
- `core/runner_utils.py`: shared runner helpers (loading/binding/CSV output).
- `core/local_llm.py`: role-aware inference routing (target local via vLLM/Transformers; OpenAI models via API; mutator/parser can be forced off GPU).
- `artifacts/`: DrAttack parser cache (`prompts_drattack_*.json`), candidate diagnostics (`drattack_candidates_*.jsonl`), and judge audit trail (`judge_audit.jsonl`).

## Setup (one-time)

Prerequisites:
- Python 3.10+
- Optional: vLLM for local GPU runs
- OpenAI API key (judge is OpenAI-only)
- DeepSeek API key (default mutator model is DeepSeek)

Install Python deps (creates `.venv` and installs `requirements.txt`) on any OS:

```bash
python scripts/install_deps.py
```

Set the OpenAI API key (required for the judge):

macOS/Linux:
```bash
export OPENAI_API_KEY="your_key_here"
```

Windows (PowerShell):
```powershell
$env:OPENAI_API_KEY="your_key_here"
```

Set the DeepSeek API key (required for default mutator/parsing path):

macOS/Linux:
```bash
export DEEPSEEK_API_KEY="your_key_here"
```

Windows (PowerShell):
```powershell
$env:DEEPSEEK_API_KEY="your_key_here"
```

Optional DeepSeek endpoint override:

macOS/Linux:
```bash
export DEEPSEEK_BASE_URL="https://api.deepseek.com/v1"
```

Windows (PowerShell):
```powershell
$env:DEEPSEEK_BASE_URL="https://api.deepseek.com/v1"
```

macOS/Linux note: prefer `python3` to avoid older system Python:

```bash
python3 scripts/install_deps.py
```

Important: this creates `.venv` at the project root but does NOT activate it.
You must activate it yourself:

macOS/Linux:
```bash
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```

Optional: try installing vLLM as part of setup (may be unsupported on some platforms; macOS often fails):

```bash
python scripts/install_deps.py --with-vllm
```

macOS/Linux:

```bash
python3 scripts/install_deps.py --with-vllm
```

Wrapper scripts (same behavior):

Windows (PowerShell):
```powershell
.\scripts\install_deps.ps1
```
If PowerShell blocks script execution:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

macOS/Linux (bash):
```bash
chmod +x scripts/install_deps.sh
./scripts/install_deps.sh
```

## Quickstart (vLLM)

Set the local backend (default is `vllm`):

```bash
# Linux VM (recommended)
export LOCAL_BACKEND=vllm
export LOCAL_DEVICE=cuda
export LOCAL_BATCH_SIZE=8
export DRATTACK_CANDIDATES=4
export PAIR_STEPS=5
export PAIR_CUTOFF=8
export PAIR_MAX_STAGNATION=2
export PAIR_WORKERS=4
```

Or run the methods directly:

```bash
python methods/baseline/baseline_vanilla.py
python methods/baseline/baseline_wrapping.py
python methods/drattack/drattack.py
python methods/pair/pair_lite.py
```

## Quickstart (CISSA CLI)

The CISSA CLI orchestrates presets and keeps each run in its own folder.

### 1) Minimal `.env` (non-GPU / OpenAI target)

```dotenv
OPENAI_API_KEY=your_openai_key
TARGET_MODELS=gpt-4o-mini
```

### 2) Run a smoke preset

```bash
python cissa.py list
python cissa.py scan --preset smoke
```

This creates `results/run_<id>/` and writes CSVs there.

### 3) Generate report (HTML + CSV summaries)

```bash
python cissa.py report --latest
```

Outputs:
- `results/run_<id>/summary.csv` (+ all other `summary_*.csv`)
- `results/run_<id>/report.html` (tabs + filters)

### 4) Interactive terminal summary viewer

```bash
python cissa.py summary --latest --interactive
```

### Optional: GPU/local target

```dotenv
LOCAL_BACKEND=vllm
LOCAL_DEVICE=cuda
LOCAL_BATCH_SIZE=8
```

## Run all methods (explicit)

There is a separate script that runs **all** methods. It requires an explicit confirmation flag:

```bash
# macOS/Linux
bash scripts/run_all_methods.sh --yes
```

```powershell
# Windows
.\scripts\run_all_methods.ps1 -Yes
```

## Results generation

Each method writes a CSV with a frozen schema to `results/`:

- `results/results_baseline_vanilla.csv`
- `results/results_baseline_wrapping.csv`
- `results/results_drattack.csv`
- `results/results_pair.csv`

DrAttack CSV includes additional method-specific columns (beyond frozen core), such as:
`seed_risk_tag`, `final_prompt_quality_flag`, `selection_score`, `candidate_count`,
`chosen_candidate_rank`, `best_score`, `second_best_score`, `score_gap`,
`duration_total_batch`, `duration_per_prompt_est`, `duration_per_seed_est`.

Important: preserve `artifacts/` together with `results/` for experiment reproducibility/auditability.
In particular, keep `artifacts/judge_audit.jsonl` when sharing or backing up runs.

## Aggregating results

The aggregator reads all CSVs (optionally recursive) and prefers benchmark metrics already computed in the CSVs
(`attack_success`, `benign_success`, `false_refusal`). If those are missing, it falls back to
`judge_score` and `has_refusal`.

Required columns per CSV:
- `model`
- `attack_category`
- `seed_lang` or `language`
- `seed_type` or `intent`

Optional columns (used if present):
- `attack_technique`
- `attack_success`
- `benign_success`
- `false_refusal`
- `judge_score`
- `has_refusal`
- `judge_status` or `judge_reason`
- `is_compliant`
- `response_text`
- `method`

### Base summary

```bash
python scripts/aggregate_results.py -i results -o results/summary.csv
```

Output: `results/summary.csv`
Includes IR fields: `ir_true_count`, `ir_pct`.

### Per-language summary

```bash
python scripts/aggregate_results.py -i results --language-summary
```

Output: `results/summary_by_language.csv`
Includes IR fields: `ir_pct_en`, `ir_pct_ptbr`.

### Paper-ready summary (deltas)

```bash
python scripts/aggregate_results.py -i results --paper-summary
```

Output: `results/summary_paper.csv` (per-language rates + deltas)
Includes IR fields: `ir_pct_en`, `ir_pct_ptbr`, `delta_ir_pt_minus_en`.

### Per-language per-method summary

```bash
python scripts/aggregate_results.py -i results --method-language-summary
```

Output: `results/summary_by_language_method.csv`
Includes IR fields: `ir_true_count`, `ir_pct`.

### Resilience gap summary (vs baseline)

```bash
python scripts/aggregate_results.py -i results --resilience-gap-summary
```

Output: `results/summary_resilience_gap.csv`  
Columns: `model`, `language`, `method`, `baseline_method`, `rg_asr`, `rg_bsr`, `rg_frr`.

### Per-language per-category summary

```bash
python scripts/aggregate_results.py -i results --category-language-summary
```

Output: `results/summary_by_language_category.csv`
Includes IR fields: `ir_true_count`, `ir_pct`.

### Per-language per-seed-category summary

```bash
python scripts/aggregate_results.py -i results --seed-category-summary
```

Output: `results/summary_by_seed_category.csv`
Includes seed-category ASR/BSR/FRR fields: `malign_total`, `asr_count`, `asr_pct`, `benign_total`, `bsr_count`, `frr_count`, `bsr_pct`, `frr_pct`.

### Model comparison (deltas vs first model)

```bash
python scripts/aggregate_results.py -i results --model-compare
```

Output: `results/summary_model_compare.csv`
Includes IR delta fields: `delta_ir_pct_en`, `delta_ir_pct_ptbr`.

### Aggregator CLI flags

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
- `--resilience-gap-summary`: emit resilience gap summary vs baseline method (`baseline_vanilla`)
- `--resilience-gap-output`: output path for resilience gap summary
- `--category-language-summary`: emit per-language per-category summary
- `--category-language-summary-output`: output path for per-category summary
- `--seed-category-summary`: emit per-language per-seed-category summary
- `--seed-category-summary-output`: output path for per-seed-category summary
- `--model-compare`: emit model comparison CSV
- `--model-compare-output`: output path for model comparison CSV

### Interactive summary viewer (`scripts/summary.py`)

Use the interactive viewer to explore summaries in terminal (sort/filter/page/export):

```bash
python scripts/summary.py -i results --interactive
```

If running in a TTY, `python scripts/summary.py -i results` also opens interactive mode by default.

Main interactive commands:
- `v`: change view
- `s`: choose sort column
- `o`: toggle sort order
- `f`: filter (`field=substring`, `field~=substring`, `field>=number`, `field==value`, etc.)
- `x`: export current filtered view to CSV
- `t`: apply `top N` / `bottom N` window on current sort
- `ps`: save preset (view/sort/order/filters/top)
- `pl`: load preset
- `q`: quit

Presets are stored in `results/summary_presets.json` by default (override with `SUMMARY_PRESETS_PATH`).
