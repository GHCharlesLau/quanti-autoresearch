# quanti-autoresearch

Autonomous quantitative empirical research powered by LLM agents. Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch).

## The Idea

In autoresearch, an LLM agent autonomously iterates on LLM pretraining code — modifying the model, training for 5 minutes, evaluating, and keeping or discarding changes. **Quanti-autoresearch applies the same idea to quantitative empirical research.**

An LLM agent autonomously:
1. Iterates on econometric specifications (feature selection, estimators, functional forms)
2. Evaluates each specification on held-out data
3. Keeps improvements, discards regressions
4. Follows a structured experimentation protocol with explicit phases

The human writes `program.md` to program the agent's research behavior (like "research org code"). The agent edits `analyze.py` to improve results. The entire process is driven by a single clear metric.

## Two Research Modes

### Prediction Mode
**Goal**: Minimize out-of-sample prediction error (`test_rmse`).
**How**: Try different feature sets, estimators (OLS, Ridge, Lasso, RF, GBM), regularization, and transformations.
**Metric**: `test_rmse` on held-out countries — lower is better.

### Causal Mode
**Goal**: Find the most robust causal estimate.
**How**: Try different control sets, fixed effects, clustering, IV strategies, and sample restrictions.
**Metric**: `robustness_score` — fraction of specifications where the treatment coefficient remains significant in the expected direction.

## Data

**World Development Indicators (WDI)** from the World Bank:
- ~150 countries, 2000-2019 (country-year panel)
- 21 indicators: GDP growth, investment, trade, education, health, governance, etc.
- Downloaded automatically via World Bank REST API — no API key needed
- Cached locally in `~/.cache/quanti-autoresearch/`

### Example Research Questions

**Prediction Mode:**
- What predicts GDP per capita growth across countries?
- Which macroeconomic indicators are most informative for growth forecasting?
- Does adding institutional/governance variables improve predictions?

**Causal Mode:**
- What is the effect of trade openness on GDP growth?
- Is the trade-growth relationship robust to different control sets and fixed effects?
- How sensitive is the estimate to sample selection and functional form?

## Quick Start

```bash
# Install dependencies
uv sync

# Download data (one-time)
uv run prepare.py

# Run baseline experiment
uv run analyze.py

# Start autonomous research loop (let Claude Code run this)
# See program.md for the full protocol
```

## Structured Experimentation Protocol

Unlike a naive "loop forever" approach, the agent follows a **structured 4-phase protocol** designed to balance exploration and exploitation:

| Phase | Name | Experiments | Objective |
|---|---|---|---|
| 1 | Broad Exploration | 1–20 | Explore the solution space quickly. Try wildly different directions. Fail fast. |
| 2 | Deepen Promising Directions | 21–50 | Take top 2–3 ideas from Phase 1 and explore variations. |
| 3 | Combine Best Ideas | 51–80 | Stack the best individual improvements into a combined specification. |
| 4 | Polish and Simplify | 81–100 | Remove unnecessary complexity. A simpler model with equal performance is strictly better. |

**Reflection Checkpoint**: After every 5 experiments, the agent must pause and reflect on what it has learned, whether it is stuck, and what to try next.

### Dual-Agent Modes

The agent switches between two modes:
- **Explorer Mode** (Phase 1, or when stuck): Try radical changes. High variance, high risk of failure. Accept crashes as information.
- **Refiner Mode** (Phase 2–4): Make small, systematic changes. Tune hyperparameters, drop/add single features. Incremental improvements.

### Keep / Discard Rules

The decision is deterministic and based on both metric improvement and complexity:

**Prediction Mode — KEEP if:**
- `test_rmse` strictly improves over the best so far, OR
- `test_rmse` is within 0.1% of best AND uses fewer features (simplification win), OR
- `test_rmse` is within 0.5% of best AND complexity does not explode

**Complexity guardrail**: If features more than double AND improvement is less than 0.5%, auto-discard.

**Causal Mode — KEEP if:**
- `robustness_score` strictly improves, OR
- `robustness_score` is equal AND uses fewer specifications

### Timeout and Compute Budget

- **Hard timeout**: Every experiment is executed via Python `subprocess.run(..., timeout=30)`. A hanging experiment is automatically killed and treated as a crash.
- **Compute budget**: The agent tracks `compute_seconds` per experiment. If more than 50% of the last 10 experiments exceed 10 seconds, the agent must pause and optimize the code for speed.
- **Target**: Average compute time under 5 seconds per experiment.

### Crash Recovery

- Log the crash in `results.tsv` with status `crash`
- Revert via `git reset --hard HEAD^`
- **Do not retry the same idea more than once**. If it crashed once, modify the idea or move on.
- If crashes exceed 3 in a row, stop and reflect. Something is fundamentally wrong.

## Design Choices

### Why a single metric?
Autoresearch works because `val_bpb` is unambiguous — the agent never needs to weigh trade-offs. Similarly, quanti-autoresearch uses a single metric per mode (`test_rmse` or `robustness_score`) so the keep/discard decision is fully deterministic.

### Why structured phases instead of "loop forever"?
An unstructured loop tends to get stuck in local optima or oscillate between similar ideas. The 4-phase protocol ensures systematic exploration before exploitation, and forces the agent to simplify at the end. The "never stop" directive is replaced by explicit exit conditions per phase.

### Why no time budget?
Unlike neural network training, econometric estimation finishes in seconds. There is no platform-dependent variation to normalize. The bottleneck is the agent's thinking time, not computation. We use a compute-time monitor instead: if experiments get slow, the agent must optimize its own code.

### Why country-level train/test split?
Splitting by country (rather than randomly) tests true out-of-sample prediction: can a model trained on 80% of countries predict outcomes for countries it has never seen? This is harder than random splits and more meaningful for policy.

### Why read-only prepare.py?
The same reason as autoresearch — the evaluation must be fixed and trustworthy. If the agent could change the evaluation, it could game the metric. The data, split, and metric computation are all read-only.

## File Structure

| File | Role | Who Edits |
|---|---|---|
| `prepare.py` | Data, split, evaluation | **No one** (read-only) |
| `analyze.py` | Specification, estimation | **Agent** (autonomously) |
| `program.md` | Research protocol | **Human** (between runs) |
| `QUANTI-AUTORESEARCH.md` | Claude Code instructions | **Human** |
| `results.tsv` | Experiment log | **Agent** (untracked by git) |

## Relationship to Autoresearch

| Aspect | Autoresearch | Quanti-Autoresearch |
|---|---|---|
| Domain | LLM pretraining | Quantitative empirical research |
| Metric | val_bpb (lower = better) | test_rmse (lower) / robustness_score (higher) |
| Time budget | 5 minutes | None needed (seconds per run) |
| Loop style | Loop forever | Structured 4-phase protocol |
| What agent changes | Model architecture, optimizer | Econometric specification, estimator |
| Data | ClimbMix 400B tokens | WDI country-year panel |
| Hardware | GPU (H100) | CPU only |
| Throughput | ~12 experiments/hour | ~100+ experiments/hour |

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager
- Internet connection (first run only, to download WDI data)
- No GPU needed
