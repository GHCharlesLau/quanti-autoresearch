"""
quanti-autoresearch analysis script.
The agent modifies this file to experiment with different specifications.

Usage:
    uv run analyze.py
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from prepare import (
    load_data, evaluate_prediction, RANDOM_SEED, TARGET, TREATMENT_VAR,
    get_feature_info,
)

# ---------------------------------------------------------------------------
# Configuration (the agent edits these and the code below)
# ---------------------------------------------------------------------------

ESTIMATOR = "ridge"
REGULARIZATION_ALPHA = 1.0
FEATURE_SUBSET = None  # None = all features; or list of column names
SCALE_FEATURES = True
IMPUTE_STRATEGY = "median"
MAX_ITER = 10000

# ---------------------------------------------------------------------------
# Feature Engineering and Estimation
# ---------------------------------------------------------------------------

def build_pipeline():
    """Build the sklearn pipeline. The agent modifies this function."""
    info = get_feature_info()
    feature_cols = info["all_features"]

    if FEATURE_SUBSET is not None:
        feature_cols = [c for c in feature_cols if c in FEATURE_SUBSET]

    steps = []

    # Imputation
    steps.append(("imputer", SimpleImputer(strategy=IMPUTE_STRATEGY)))

    # Scaling
    if SCALE_FEATURES:
        steps.append(("scaler", StandardScaler()))

    # Estimator
    steps.append(("estimator", Ridge(
        alpha=REGULARIZATION_ALPHA,
        random_state=RANDOM_SEED,
        max_iter=MAX_ITER,
    )))

    return Pipeline(steps), feature_cols


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()

    X_train, X_test, y_train, y_test, feature_info = load_data()

    pipe, feature_cols = build_pipeline()

    # Select feature columns
    X_train_sel = X_train[feature_cols]
    X_test_sel = X_test[feature_cols]

    # Fit and predict
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_train_sel, y_train)
    y_pred = pipe.predict(X_test_sel)

    # Evaluate
    metrics = evaluate_prediction(y_test, y_pred)

    # Count effective features (non-NaN after imputation)
    n_features = len(feature_cols)

    t_end = time.time()

    # Print results in greppable format (DO NOT change this format)
    print("---")
    print(f"test_rmse:        {metrics['test_rmse']:.6f}")
    print(f"test_r2:          {metrics['test_r2']:.6f}")
    print(f"test_mae:         {metrics['test_mae']:.6f}")
    print(f"n_features:       {n_features}")
    print(f"compute_seconds:  {t_end - t_start:.1f}")
    print(f"estimator:        {ESTIMATOR}")
    print(f"description:      baseline ridge regression with all WDI features")


if __name__ == "__main__":
    main()
