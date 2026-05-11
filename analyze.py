"""
quanti-autoresearch analysis script.

Usage:
    uv run analyze.py
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from prepare import (
    load_data, evaluate_prediction, RANDOM_SEED, TARGET, TREATMENT_VAR,
    get_feature_info,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ESTIMATOR = "elasticnet"
REGULARIZATION_ALPHA = 0.01
L1_RATIO = 0.5
SCALE_FEATURES = True
IMPUTE_STRATEGY = "median"
MAX_ITER = 10000

# ---------------------------------------------------------------------------
# Feature Engineering (applied before pipeline on DataFrames)
# ---------------------------------------------------------------------------

def engineer_features(X, drop_cols=None):
    """Add log transforms, squared terms, and interaction terms."""
    X = X.copy()

    # Drop high-missingness features
    if drop_cols:
        X = X.drop(columns=[c for c in drop_cols if c in X.columns], errors="ignore")

    # Log transforms for positive-valued features
    log_cols = ["population_total", "life_expectancy",
                "gross_capital_formation", "trade_openness", "fdi_net_inflow"]
    for col in log_cols:
        if col in X.columns:
            X[f"log_{col}"] = np.log1p(np.abs(X[col]))

    # Squared terms for key variables (capturing nonlinear effects)
    sq_cols = ["inflation_gdp", "fdi_net_inflow", "gov_expenditure"]
    for col in sq_cols:
        if col in X.columns:
            X[f"{col}_sq"] = X[col] ** 2

    # More interaction terms from growth theory
    if "gross_capital_formation" in X.columns and "education_expenditure" in X.columns:
        X["investment_x_education"] = X["gross_capital_formation"] * X["education_expenditure"]
    if "trade_openness" in X.columns and "fdi_net_inflow" in X.columns:
        X["trade_x_fdi"] = X["trade_openness"] * X["fdi_net_inflow"]
    if "urban_population_pct" in X.columns and "internet_users_pct" in X.columns:
        X["urban_x_internet"] = X["urban_population_pct"] * X["internet_users_pct"]
    if "industry_pct_gdp" in X.columns and "services_pct_gdp" in X.columns:
        X["industry_x_services"] = X["industry_pct_gdp"] * X["services_pct_gdp"]
    if "life_expectancy" in X.columns and "education_expenditure" in X.columns:
        X["health_x_education"] = X["life_expectancy"] * X["education_expenditure"]
    if "access_electricity_pct" in X.columns and "internet_users_pct" in X.columns:
        X["infra_x_digital"] = X["access_electricity_pct"] * X["internet_users_pct"]
    if "agriculture_pct_gdp" in X.columns and "exports_pct_gdp" in X.columns:
        X["agri_x_exports"] = X["agriculture_pct_gdp"] * X["exports_pct_gdp"]

    return X


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

def build_pipeline(n_features_in):
    """Build the sklearn pipeline (operates on numpy arrays after engineering)."""
    steps = []
    steps.append(("imputer", SimpleImputer(strategy=IMPUTE_STRATEGY)))
    if SCALE_FEATURES:
        steps.append(("scaler", StandardScaler()))
    steps.append(("estimator", ElasticNet(
        alpha=REGULARIZATION_ALPHA,
        l1_ratio=L1_RATIO,
        random_state=RANDOM_SEED,
        max_iter=MAX_ITER,
    )))
    return Pipeline(steps)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()

    X_train, X_test, y_train, y_test, feature_info = load_data()

    # Apply feature engineering on DataFrames before pipeline
    DROP_HIGH_MISSING = ["gini_index", "education_expenditure"]
    X_train_eng = engineer_features(X_train, drop_cols=DROP_HIGH_MISSING)
    X_test_eng = engineer_features(X_test, drop_cols=DROP_HIGH_MISSING)

    pipe = build_pipeline(X_train_eng.shape[1])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_train_eng, y_train)
    y_pred = pipe.predict(X_test_eng)

    metrics = evaluate_prediction(y_test, y_pred)
    n_features = X_train_eng.shape[1]

    t_end = time.time()

    print("---")
    print(f"test_rmse:        {metrics['test_rmse']:.6f}")
    print(f"test_r2:          {metrics['test_r2']:.6f}")
    print(f"test_mae:         {metrics['test_mae']:.6f}")
    print(f"n_features:       {n_features}")
    print(f"compute_seconds:  {t_end - t_start:.1f}")
    print(f"estimator:        {ESTIMATOR}")
    print(f"description:      drop gini + education_expend + feature eng")


if __name__ == "__main__":
    main()
