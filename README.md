# quanti-autoresearch

Autonomous quantitative empirical research powered by LLM agents. Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch).

## The Idea

In autoresearch, an LLM agent autonomously iterates on LLM pretraining code — modifying the model, training for 5 minutes, evaluating, and keeping or discarding changes. **Quanti-autoresearch applies the same idea to quantitative empirical research.**

An LLM agent autonomously:
1. Iterates on econometric specifications (feature selection, estimators, functional forms)
2. Evaluates each specification on held-out data
3. Keeps improvements, discards regressions
4. Repeats indefinitely — running ~100+ experiments per hour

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
- Downloaded automatically via `wbgapi` — no API key needed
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

## Design Choices

### Why a single metric?
Autoresearch works because `val_bpb` is unambiguous — the agent never needs to weigh trade-offs. Similarly, quanti-autoresearch uses a single metric per mode (`test_rmse` or `robustness_score`) so the keep/discard decision is fully deterministic.

### Why no time budget?
Unlike neural network training, econometric estimation finishes in seconds. There is no platform-dependent variation to normalize. The bottleneck is the agent's thinking time, not computation.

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
| What agent changes | Model architecture, optimizer | Econometric specification, estimator |
| Data | ClimbMix 400B tokens | WDI country-year panel |
| Hardware | GPU (H100) | CPU only |
| Throughput | ~12 experiments/hour | ~100+ experiments/hour |

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager
- Internet connection (first run only, to download WDI data)
- No GPU needed
