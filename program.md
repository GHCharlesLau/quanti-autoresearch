# quanti-autoresearch

This is an experiment to have the LLM conduct autonomous quantitative empirical research — iterating on econometric specifications, comparing estimators, and improving research design.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `may11`). The branch `quanti/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b quanti/<tag>` from current main.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `QUANTI-AUTORESEARCH.md` — project overview, principles, and technical details.
   - `prepare.py` — fixed data loading, cleaning, train/test split, evaluation functions. Do not modify.
   - `analyze.py` — the file you modify. Model specification, feature engineering, estimator choice.
4. **Verify data exists**: Check `~/.cache/quanti-autoresearch/wdi_panel.parquet`. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Dual Research Modes

This framework supports two research modes:

### Prediction Mode (default)

The goal is to minimize out-of-sample prediction error on the target variable (GDP per capita growth). The metric is `test_rmse` — lower is better.

You can try:
- Different feature subsets and engineered features (interactions, polynomials, lagged variables)
- Different imputation strategies (median, mean, KNN, iterative)
- Different estimators (OLS, Ridge, Lasso, ElasticNet, PLS, PCR, Random Forest, Gradient Boosting)
- Different regularization parameters
- Different scaling/normalization strategies

### Causal Mode (advanced)

The goal is to find the most robust causal estimate of the treatment variable (trade openness) on the outcome (GDP per capita growth). The metric is `robustness_score` — higher is better. Robustness is the fraction of reasonable specifications where the treatment coefficient remains statistically significant (p < 0.05) in the expected direction.

You can try:
- Different control variable sets (institutional, geographic, macroeconomic)
- Different fixed effects (country FE, year FE, both)
- Different standard error clustering (by country, by year, robust)
- Instrumental variable strategies
- Different sample restrictions (drop outliers, restrict to developing countries)
- Different functional forms (log, levels, interaction terms)

The agent selects the mode by how it structures `analyze.py`. The mode is not a flag — it's determined by what the code does.

## Experimentation

Each experiment runs on a single CPU. The analysis script typically finishes in seconds. You launch it as: `uv run analyze.py`.

**What you CAN do:**
- Modify `analyze.py` — this is the only file you edit. Everything is fair game: feature engineering, estimator choice, hyperparameters, specification, pipeline structure.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed data loading, train/test split, and evaluation functions.
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation functions. The `evaluate_prediction` and `evaluate_causal` functions in `prepare.py` are the ground truth metrics.

**The goal depends on the mode:**
- **Prediction Mode**: get the lowest `test_rmse`.
- **Causal Mode**: get the highest `robustness_score`.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 RMSE improvement from adding 50 interaction terms? Probably not worth it. A 0.001 RMSE improvement from removing a redundant feature? Keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so you will run the analysis script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
test_rmse:        1.234567
test_r2:          0.456789
test_mae:         0.987654
n_features:       18
compute_seconds:  2.3
estimator:        ridge
description:      baseline ridge regression with all WDI features
```

You can extract the key metrics:

```
grep "^test_rmse:\|^n_features:" run.log
```

For causal mode, the output will look like:

```
---
robustness_score: 0.850000
coef_mean:        0.234567
coef_std:         0.056789
frac_significant: 0.900000
n_specifications: 20
compute_seconds:  5.1
estimator:        OLS with robust SE
description:      effect of trade openness on GDP growth
```

```
grep "^robustness_score:\|^n_specifications:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

### Prediction Mode TSV format

```
commit	test_rmse	test_r2	n_features	status	description
```

1. git commit hash (short, 7 chars)
2. test_rmse achieved (e.g. 1.234567) — use 0.000000 for crashes
3. test_r2 achieved (e.g. 0.456789) — use 0.000000 for crashes
4. number of features used — use 0 for crashes
5. status: `keep`, `discard`, or `crash`
6. short text description of what this experiment tried

Example:

```
commit	test_rmse	test_r2	n_features	status	description
a1b2c3d	1.234567	0.456789	18	keep	baseline ridge
b2c3d4e	1.189000	0.501234	18	keep	add log(population) transformation
c3d4e5f	1.300000	0.380000	18	discard	switch to OLS (no regularization)
d4e5f6g	0.000000	0.000000	0	crash	invalid feature subset
```

### Causal Mode TSV format

```
commit	robustness_score	coef_mean	coef_std	n_specifications	status	description
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `quanti/may11` or `quanti/may11-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `analyze.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run analyze.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^test_rmse:\|^n_features:" run.log` (Prediction Mode) or `grep "^robustness_score:\|^n_specifications:" run.log` (Causal Mode)
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the TSV (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If the metric improved (lower test_rmse or higher robustness_score), you "advance" the branch, keeping the git commit
9. If the metric is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take only seconds to a few minutes. If a run exceeds 60 seconds, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (data issue, convergence failure, or a bug), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a wrong column name), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the TSV, and move on.

**Complexity guardrail**: If n_features increases by more than 2x AND the metric improvement is less than 0.5% relative improvement, discard. This prevents kitchen-sink feature explosions.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read econometrics literature, re-read the data for new angles, try combining previous near-misses, try more radical specification changes. The loop runs until the human interrupts you, period.

## Suggested experiment progression

Here is a rough progression of ideas to try (not exhaustive — use your judgment):

### Prediction Mode progression

1. **Baseline**: Run as-is (Ridge with all features)
2. **Feature selection**: Try removing features with high missingness
3. **Estimator comparison**: OLS, Lasso, ElasticNet
4. **Regularization tuning**: Try different alpha values (0.01, 0.1, 1.0, 10.0, 100.0)
5. **Feature engineering**: Log transforms, interactions (investment × education), lagged variables
6. **Advanced estimators**: PLS regression, PCR, Random Forest, Gradient Boosting
7. **Imputation**: Try KNN imputation, iterative imputation, or dropping features with >50% missing
8. **Nonlinear features**: Polynomial features on key variables
9. **Feature importance analysis**: Use Lasso coefficients or RF feature importances to guide selection
10. **Combine best ideas**: Stack the best-performing individual changes

### Causal Mode progression

1. **Bivariate**: Simple regression of GDP growth on trade openness
2. **Add controls**: Investment, education, population growth
3. **Fixed effects**: Country FE, year FE, two-way FE
4. **Clustered standard errors**: By country, by year
5. **Different control sets**: Institutional controls, geographic controls, macro controls
6. **Sample restrictions**: Drop outliers, restrict to developing countries, restrict to post-2005
7. **Lagged treatment**: Trade openness lagged by 1-5 years
8. **Interaction terms**: Trade × education, trade × institutions
9. **Different functional forms**: Log-log, semi-log
10. **Specification curve**: Run all reasonable specifications and compute robustness_score

