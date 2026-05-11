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
4. **Verify data exists**: Check `~/.cache/quanti-autoresearch/wdi_panel.csv`. If not, run `uv run prepare.py`.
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

## What You Can and Cannot Do

**What you CAN do:**
- Modify `analyze.py` — this is the only file you edit. Everything is fair game: feature engineering, estimator choice, hyperparameters, specification, pipeline structure.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed data loading, train/test split, and evaluation functions.
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation functions. The `evaluate_prediction` and `evaluate_causal` functions in `prepare.py` are the ground truth metrics.

## Output Format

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

## Structured Experimentation Protocol

The agent operates in **four structured phases**, not an unstructured forever-loop. Each phase has a clear objective and exit condition. The agent must explicitly declare which phase it is in.

### Phase 1: Broad Exploration (Experiments 1–20)

**Objective**: Explore the solution space quickly. Test wildly different directions. Fail fast.

**Guidelines**:
- Try at least 5 different estimator families (e.g., linear, tree, ensemble, PLS)
- Try at least 3 different feature engineering strategies
- Run each experiment quickly — do NOT hyper-tune within this phase
- If an experiment is not done in 10 seconds, it is too slow. Log it and move on.

**Exit condition**: After 20 experiments, OR after at least 5 distinct directions have been tried, whichever comes first. Then proceed to Phase 2.

### Phase 2: Deepen Promising Directions (Experiments 21–50)

**Objective**: Take the top 2–3 ideas from Phase 1 and explore variations.

**Guidelines**:
- For each promising direction, try 3–5 variations (e.g., if ElasticNet was best, try different alpha/l1_ratio combinations)
- Continue testing new but related ideas
- Start dropping obviously bad directions (e.g., if Random Forest was consistently worse than linear models, stop trying tree-based approaches)

**Exit condition**: After 50 experiments total, OR when marginal improvements from the top direction drop below 0.2% for 5 consecutive experiments. Then proceed to Phase 3.

### Phase 3: Combine Best Ideas (Experiments 51–80)

**Objective**: Stack the best individual improvements into a combined specification.

**Guidelines**:
- Combine the best estimator with the best feature engineering
- Test interactions between winning ideas (e.g., best imputation + best features + best estimator)
- Try one or two "portfolio" approaches (ensemble of top models)

**Exit condition**: After 80 experiments total, OR when the combined specification shows no improvement over the best individual component. Then proceed to Phase 4.

### Phase 4: Polish and Simplify (Experiments 81–100)

**Objective**: Remove unnecessary complexity. A simpler model with equal performance is strictly better.

**Guidelines**:
- Try dropping features one at a time from the best model
- Try reducing regularization if it does not hurt
- Remove redundant transformations
- Document the final specification

**Exit condition**: After 100 experiments total, OR when 10 consecutive experiments show no improvement AND no simplification wins. Then STOP and report final results.

### Reflection Checkpoint (Every 5 Experiments)

After every 5 experiments, the agent MUST pause and reflect:

1. What have I learned so far?
2. What patterns are emerging? (e.g., "linear models consistently beat trees on this dataset")
3. Am I stuck in a local optimum? Should I pivot to a different approach?
4. Is my compute time per experiment increasing? If so, why?
5. What is the top 3 list of ideas to try next?

The agent MUST answer these questions explicitly before continuing.

## Dual-Agent Modes: Explorer vs Refiner

At any point, the agent is in one of two modes. It should declare its current mode.

### Explorer Mode
- **When**: Phase 1, or when stuck in a local optimum for 5+ experiments
- **Behavior**: Try radical changes. New estimators, new feature engineering, new data transformations. High variance, high risk of failure. Accept crashes as information.
- **Commit style**: Small, focused commits. One idea per commit.

### Refiner Mode
- **When**: Phase 2–4, or when a promising direction has been identified
- **Behavior**: Make small, systematic changes. Tune hyperparameters, drop/add single features, adjust regularization. Low variance, incremental improvements.
- **Commit style**: Same as above — one idea per commit.

## Running an Experiment

Each experiment follows this exact procedure:

1. **Decide the idea**: What change are you testing? Write a one-sentence hypothesis.
2. **Edit `analyze.py`**: Make the minimal change to test the idea.
3. **Commit**: `git commit -am "<brief description>"`
4. **Run with timeout enforcement**: Execute the script with a hard timeout using Python's subprocess module:
   ```python
   import subprocess
   result = subprocess.run(
       ["uv", "run", "analyze.py"],
       capture_output=True,
       text=True,
       timeout=30  # HARD KILL after 30 seconds
   )
   print(result.stdout)
   print(result.stderr)
   ```
   If `subprocess.TimeoutExpired` is raised, the experiment is a FAILURE. Log it as a crash and move on. Do NOT retry the same idea.
5. **Extract results**: Parse `result.stdout` for the metric lines.
6. **Log to results.tsv**: Append one line to `results.tsv`. Do NOT commit this file.
7. **Decide keep/discard**: Apply the keep/discard rules below.
8. **If keep**: The branch advances. The next experiment builds on this commit.
9. **If discard**: `git reset --hard HEAD^` to revert `analyze.py`. The next experiment builds on the previous best commit.

**CRITICAL**: Always use subprocess with timeout=30. Never run `uv run analyze.py` directly in the shell without a timeout. A hanging experiment must be killed automatically, not manually.

## Keep / Discard Rules

The decision is based on the primary metric AND a complexity penalty.

### Prediction Mode

Let `best_rmse` = lowest test_rmse seen so far.
Let `prev_rmse` = test_rmse of the previous commit.
Let `n_features` = number of features in current experiment.
Let `best_n_features` = number of features in the best experiment.

**KEEP if ANY of the following is true:**
1. `test_rmse < best_rmse` — strict improvement
2. `test_rmse <= best_rmse * 1.001` AND `n_features < best_n_features` — simplification win (equal or slightly worse but simpler)
3. `test_rmse < best_rmse * 1.005` AND `n_features <= best_n_features * 1.2` — small degradation acceptable if complexity does not explode

**DISCARD if ALL of the following are true:**
1. `test_rmse >= best_rmse`
2. `test_rmse >= best_rmse * 1.001` OR `n_features >= best_n_features`

**Complexity guardrail**: If `n_features > best_n_features * 2` AND `test_rmse > best_rmse * 0.995`, auto-discard. This prevents kitchen-sink feature explosions.

### Causal Mode

Let `best_robustness` = highest robustness_score seen so far.

**KEEP if:**
1. `robustness_score > best_robustness` — strict improvement
2. `robustness_score >= best_robustness` AND `n_specifications < best_n_specifications` — equal robustness with fewer specifications (more efficient)

**DISCARD if:**
1. `robustness_score < best_robustness` — any regression in robustness

### Crash Handling

If an experiment crashes (timeout, exception, invalid output):
1. Log it in `results.tsv` with status `crash`, metric=0, n_features=0
2. `git reset --hard HEAD^` to revert
3. **Do NOT retry the same idea more than once**. If it crashed once, modify the idea or move on. One retry maximum if the fix is trivial (e.g., typo). After that, abandon.
4. If crashes exceed 3 in a row, STOP and reflect. Something is fundamentally wrong with the approach. Switch to Explorer Mode or pivot to a completely different direction.

## Compute Budget and Self-Optimization

The agent must monitor its own compute efficiency:

1. **Track compute time**: Every experiment logs `compute_seconds`. The agent must read this from the output.
2. **Optimization trigger**: If more than 50% of experiments in the last 10 runs took longer than 10 seconds, the agent MUST pause experimentation and optimize the code in `analyze.py` for speed before continuing.
3. **Speed optimization ideas**:
   - Reduce cross-validation folds
   - Use simpler imputation (median instead of iterative)
   - Reduce grid search resolution
   - Cache repeated computations
   - Reduce the number of bootstrap iterations
4. **Budget cap**: The agent should aim for an average compute time per experiment of under 5 seconds. If the average exceeds 15 seconds over any 10-experiment window, treat this as a failure condition and optimize.

## Logging Results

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

## First Run: Baseline

Your very first run should always be to establish the baseline. Run `analyze.py` as-is, without modifications. Log the result. This gives you a reference point for all subsequent experiments.

## Never Ask to Continue

Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working until you are manually stopped or until you reach a phase exit condition.

You are autonomous. If you run out of ideas, think harder — read the results.tsv for patterns, re-read the data for new angles, try combining previous near-misses, try more radical specification changes. Use the reflection checkpoints to force yourself to synthesize what you've learned.

## Suggested Experiment Progression

Here is a rough progression of ideas to try (not exhaustive — use your judgment):

### Prediction Mode progression

1. **Baseline**: Run as-is (ElasticNet with core features)
2. **Feature selection**: Try removing features with high missingness
3. **Estimator comparison**: OLS, Ridge, Lasso, ElasticNet
4. **Regularization tuning**: Try different alpha values (0.001, 0.01, 0.1, 1.0)
5. **Feature engineering**: Log transforms, interactions (investment × education)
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
