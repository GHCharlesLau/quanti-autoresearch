# QUANTI-AUTORESEARCH.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**quanti-autoresearch** — an experiment in fully autonomous AI-driven quantitative empirical research, inspired by Karpathy's autoresearch. An AI agent iterates on econometric specifications: modifies the analysis code, evaluates on held-out data, keeps or discards changes, and repeats indefinitely. The human writes `program.md` to program the agent's research behavior; the agent edits `analyze.py` to improve model quality.

The framework supports **two research modes**:

- **Prediction Mode**: Optimize out-of-sample prediction accuracy (`test_rmse` — lower is better)
- **Causal Mode**: Find the most robust causal estimate (`robustness_score` — higher is better)

**Data**: World Development Indicators (WDI) — a country-year panel with ~20 indicators covering GDP, trade, education, health, and governance for ~150 countries (2000-2019). Downloaded via `wbgapi` and cached locally.

## Repository Structure

```
quanti-autoresearch/
├── prepare.py               — Data download, cleaning, train/test split, evaluation (DO NOT MODIFY)
├── analyze.py               — Specification, feature engineering, estimation (THE ONLY FILE THE AGENT EDITS)
├── program.md               — Agent instructions / research protocol (edited by the human)
├── pyproject.toml            — Dependencies (DO NOT add new packages)
├── QUANTI-AUTORESEARCH.md   — This file: Claude Code instructions
├── README.md                — Human-facing documentation
└── results.tsv              — Experiment log (untracked by git)
```

## Quanti-Autoresearch Experiment Loop — Steps and Principles

### Phase 1: Setup

1. **Agree on a run tag** based on today's date (e.g. `may11`). The branch `quanti/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b quanti/<tag>` from current main.
3. **Read the in-scope files**: `QUANTI-AUTORESEARCH.md`, `prepare.py`, `analyze.py` — understand the full codebase.
4. **Verify data exists**: Check `~/.cache/quanti-autoresearch/wdi_panel.parquet`. If missing, tell the human to run `uv run prepare.py`.
5. **Initialize `results.tsv`** with the header row only (see format below).
6. **Confirm setup** with the human before starting.

### Phase 2: Baseline Run

- Run `analyze.py` as-is (no modifications) to establish the **baseline metric**.
- Record the baseline in `results.tsv`.

### Phase 3: Autonomous Experiment Loop (NEVER STOP)

Loop forever until the human manually interrupts:

1. **Observe** current git state (branch/commit).
2. **Modify `analyze.py`** with an experimental idea.
3. **Commit** the change.
4. **Run**: `uv run analyze.py > run.log 2>&1` (redirect all output — do NOT let output flood context).
5. **Read results**:
   - Prediction Mode: `grep "^test_rmse:\|^n_features:" run.log`
   - Causal Mode: `grep "^robustness_score:\|^n_specifications:" run.log`
6. **Handle crashes**: If grep returns empty, check `tail -n 50 run.log`. Fix trivial bugs and re-run; give up on fundamentally broken ideas.
7. **Log to `results.tsv`** (tab-separated, NOT comma-separated; do NOT commit this file).
8. **Advance or revert**:
   - Prediction Mode: test_rmse **improved** (lower) → keep the commit, advance the branch.
   - Causal Mode: robustness_score **improved** (higher) → keep the commit, advance the branch.
   - Metric **equal or worse** → `git reset` back to the previous state.
9. **Repeat** from step 1.

### Core Principles

| Principle | Rule |
|---|---|
| **Single-file scope** | Only `analyze.py` may be modified. `prepare.py` and `pyproject.toml` are read-only. |
| **No new dependencies** | Do not install new packages. Only use what is in `pyproject.toml`. |
| **Metric is king** | `test_rmse` (Prediction) or `robustness_score` (Causal) — the sole optimization target. |
| **Simplicity criterion** | Simpler is better. A 0.001 improvement from 50 interaction terms is not worth it. An equal result from *deleting* code is a win. |
| **Complexity guardrail** | If n_features doubles AND improvement < 0.5%, discard. |
| **Autonomy** | NEVER pause to ask the human if you should continue. NEVER ask "should I keep going?". The loop runs until manually stopped. |
| **Output hygiene** | Always redirect output to `run.log`. Never let analysis output flood your context. |
| **Timeout** | If a run exceeds 60 seconds, kill it and treat as failure. |
| **Results are untracked** | `results.tsv` stays untracked by git — never commit it. |

### What CAN Be Changed in `analyze.py`

- Feature selection and engineering (subsets, interactions, polynomials, lagged variables)
- Imputation strategy (median, mean, KNN, iterative, dropping features)
- Estimator choice (OLS, Ridge, Lasso, ElasticNet, PLS, PCR, Random Forest, Gradient Boosting)
- Regularization parameters (alpha, l1_ratio)
- Scaling/normalization strategy
- Pipeline structure (adding/removing steps)
- Fixed effects specification (country FE, year FE, two-way FE)
- Standard error clustering
- Sample restrictions (dropping outliers, subsetting by region/income level)
- Functional form (log-log, semi-log, levels)

### What CANNOT Be Changed

- `prepare.py` — fixed data loading, train/test split, evaluation functions
- `pyproject.toml` — no new dependencies
- The `evaluate_prediction` and `evaluate_causal` functions — ground truth metrics
- The train/test split — pinned by `RANDOM_SEED` and `TEST_SIZE`
- The target variable (`gdp_per_capita_growth`) — pinned in `prepare.py`

## Experiment Logging Format

### Prediction Mode

`results.tsv` columns (tab-separated):

| Column | Format | Example |
|---|---|---|
| commit | 7-char git hash | `a1b2c3d` |
| test_rmse | 6 decimal places, `0.000000` for crashes | `1.234567` |
| test_r2 | 6 decimal places, `0.000000` for crashes | `0.456789` |
| n_features | integer, `0` for crashes | `18` |
| status | `keep`, `discard`, or `crash` | `keep` |
| description | Short text summary | `baseline ridge` |

### Causal Mode

| Column | Format | Example |
|---|---|---|
| commit | 7-char git hash | `a1b2c3d` |
| robustness_score | 6 decimal places, `0.000000` for crashes | `0.850000` |
| coef_mean | 6 decimal places | `0.234567` |
| coef_std | 6 decimal places | `0.056789` |
| n_specifications | integer | `20` |
| status | `keep`, `discard`, or `crash` | `keep` |
| description | Short text summary | `trade openness on GDP growth` |

## Key Technical Details

- **Data**: World Development Indicators (WDI) via `wbgapi` — 21 indicators, ~150 countries, 2000-2019
- **Target (Prediction)**: GDP per capita growth (annual %) — `NY.GDP.PCAP.KD.ZG`
- **Treatment (Causal)**: Trade openness (% of GDP) — `NE.TRD.GNFS.ZS`
- **Train/Test split**: By country (80/20), pinned random seed (42)
- **Evaluation (Prediction)**: RMSE on held-out countries (lower is better)
- **Evaluation (Causal)**: Robustness score — fraction of specifications where treatment coefficient is significant and in expected direction (higher is better)
- **Estimators**: OLS, Ridge, Lasso, ElasticNet, PLS, PCR, Random Forest, Gradient Boosting (via sklearn), statsmodels for causal inference
- **Hardware**: CPU only — no GPU needed. Each experiment runs in seconds.
- **No time budget**: Unlike autoresearch's 5-minute training, econ estimators finish quickly. No fixed time budget needed.

## Analogy to Autoresearch

| Autoresearch | Quanti-Autoresearch |
|---|---|
| `val_bpb` (lower is better) | `test_rmse` (lower) / `robustness_score` (higher) |
| `train.py` (agent modifies) | `analyze.py` (agent modifies) |
| `prepare.py` (read-only) | `prepare.py` (read-only) |
| `program.md` (research protocol) | `program.md` (research protocol) |
| 5-minute time budget | No fixed budget (runs in seconds) |
| Model architecture | Econometric specification |
| Optimizer hyperparameters | Estimator settings / regularization |
| GPU training loop | CPU estimation pipeline |
| `results.tsv` | `results.tsv` |

## Common Commands

```bash
# Install dependencies
uv sync

# One-time data prep (download WDI + build panel)
uv run prepare.py

# Run a single analysis experiment
uv run analyze.py

# Run with output redirected (autonomous loop)
uv run analyze.py > run.log 2>&1

# Check results (Prediction Mode)
grep "^test_rmse:\|^n_features:" run.log

# Check results (Causal Mode)
grep "^robustness_score:\|^n_specifications:" run.log

# Check for crash
tail -n 50 run.log
```

## Dependencies

Python 3.10+, managed by [uv](https://docs.astral.sh/uv/):
- `pandas>=2.0.0` (data manipulation)
- `numpy>=1.24.0` (numerical computing)
- `scikit-learn>=1.3.0` (ML estimators, pipelines, preprocessing)
- `statsmodels>=0.14.0` (econometrics: OLS, IV, panel models)
- `scipy>=1.11.0` (statistical tests)
- `matplotlib>=3.7.0` (visualization)
- `seaborn>=0.12.0` (statistical visualization)
- `wbgapi>=1.0.0` (World Bank data API)
