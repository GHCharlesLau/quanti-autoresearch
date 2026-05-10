"""
Data preparation and evaluation for quanti-autoresearch experiments.
Downloads World Development Indicators (WDI) and constructs a country-year panel.

Usage:
    python prepare.py                  # full prep (download + build panel)
    python prepare.py --years 2010-2019 # custom year range

Data is stored in ~/.cache/quanti-autoresearch/.
"""

import os
import sys
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

RANDOM_SEED = 42
TEST_SIZE = 0.2  # fraction of countries held out for testing

# Target variable for Prediction Mode
TARGET = "gdp_per_capita_growth"

# Treatment variable for Causal Mode
TREATMENT_VAR = "trade_openness"

# Year range
YEAR_START = 2000
YEAR_END = 2019

# ---------------------------------------------------------------------------
# WDI Indicator Definitions
# ---------------------------------------------------------------------------

# {column_name: wdi_indicator_code}
INDICATORS = {
    "gdp_per_capita_growth":   "NY.GDP.PCAP.KD.ZG",
    "gdp_growth":              "NY.GDP.MKTP.KD.ZG",
    "gross_capital_formation": "NE.GDI.FTOT.ZS",
    "trade_openness":          "NE.TRD.GNFS.ZS",
    "fdi_net_inflow":          "BX.KLT.DINV.WD.GD.ZS",
    "inflation_gdp":           "NY.GDP.DEFL.KD.ZG",
    "gov_expenditure":         "NE.CON.GOVT.ZS",
    "education expenditure":   "SE.XPD.TOTL.GD.ZS",
    "population_growth":       "SP.POP.GROW",
    "population_total":        "SP.POP.TOTL",
    "urban_population_pct":    "SP.URB.TOTL.IN.ZS",
    "life_expectancy":         "SP.DYN.LE00.IN",
    "gini_index":              "SI.POV.GINI",
    "co2_emissions":           "EN.ATM.CO2E.PC",
    "internet_users_pct":      "IT.NET.USER.ZS",
    "access_electricity_pct":  "EG.ELC.ACCS.ZS",
    "exports_pct_gdp":         "NE.EXP.GNFS.ZS",
    "imports_pct_gdp":         "NE.IMP.GNFS.ZS",
    "industry_pct_gdp":        "NV.IND.TOTL.ZS",
    "services_pct_gdp":        "NV.SRV.TOTL.ZS",
    "agriculture_pct_gdp":     "NV.AGR.TOTL.ZS",
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "quanti-autoresearch")
DATA_DIR = CACHE_DIR
PANEL_FILE = os.path.join(DATA_DIR, "wdi_panel.parquet")


# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------

def download_data(year_start=YEAR_START, year_end=YEAR_END, force=False):
    """Download WDI indicators and build a country-year panel."""
    if os.path.exists(PANEL_FILE) and not force:
        print(f"Data: panel already exists at {PANEL_FILE}")
        return

    os.makedirs(DATA_DIR, exist_ok=True)

    try:
        import wbgapi as wb
    except ImportError:
        print("Error: wbgapi not installed. Run `uv sync` first.")
        sys.exit(1)

    print(f"Data: downloading WDI indicators ({year_start}-{year_end})...")
    indicator_codes = list(INDICATORS.values())
    indicator_names = list(INDICATORS.keys())

    # Download data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = wb.data.DataFrame(
            indicator_codes,
            time=range(year_start, year_end + 1),
            skipBlanks=True,
            labels=False,
        )

    # wb returns a DataFrame with economycode as index and year columns like 'YR2010'
    # Reshape to long format
    df = df.reset_index()
    # The index columns are 'economy' (country code) and 'series' (indicator code)
    # Melt to long format
    id_cols = [c for c in df.columns if not c.startswith('YR') and c != 'index']
    if 'economy' not in df.columns and 'index' in df.columns:
        # Older wbgapi versions
        df = df.rename(columns={'index': 'economy'})

    # Find year columns
    yr_cols = [c for c in df.columns if c.startswith('YR')]

    if len(id_cols) >= 2:
        # Has economy and series columns
        df_long = df.melt(
            id_vars=id_cols[:2],
            value_vars=yr_cols,
            var_name='year',
            value_name='value',
        )
        df_long['year'] = df_long['year'].str.replace('YR', '').astype(int)
        # Pivot to get indicators as columns
        series_col = id_cols[1] if id_cols[0] == 'economy' else id_cols[0]
        panel = df_long.pivot_table(
            index=['economy', 'year'],
            columns=series_col,
            values='value',
        ).reset_index()
    else:
        # Alternative format: economy as index, multi-level columns
        print("Data: reshaping alternative format...")
        panel = df.set_index('economy')
        panel = panel.stack()
        panel = panel.reset_index()
        panel.columns = ['economy', 'series'] + list(range(len(panel.columns) - 2))
        panel = panel.melt(
            id_vars=['economy', 'series'],
            var_name='year_idx',
            value_name='value',
        )
        panel = panel.pivot_table(
            index=['economy', 'year_idx'],
            columns='series',
            values='value',
        ).reset_index()
        panel = panel.rename(columns={'year_idx': 'year'})

    # Rename indicator codes to human-readable names
    code_to_name = {v: k for k, v in INDICATORS.items()}
    rename_map = {col: code_to_name.get(col, col) for col in panel.columns}
    panel = panel.rename(columns=rename_map)

    # Remove aggregate regions (keep only country-level data)
    # WDI country codes: 3-letter codes are countries, others are regions
    # Filter to keep only rows where economy code is 3 letters
    panel = panel[panel['economy'].str.len() == 3].copy()

    # Drop rows where target is missing
    panel = panel.dropna(subset=[TARGET]).copy()

    # Drop countries with fewer than 5 observations
    country_counts = panel.groupby('economy').size()
    valid_countries = country_counts[country_counts >= 5].index
    panel = panel[panel['economy'].isin(valid_countries)].copy()

    # Save
    panel.to_parquet(PANEL_FILE, index=False)
    print(f"Data: panel saved to {PANEL_FILE}")
    print(f"Data: {panel['economy'].nunique()} countries, {len(panel)} country-year observations")
    print(f"Data: {panel.columns.tolist()}")


# ---------------------------------------------------------------------------
# Runtime utilities (imported by analyze.py)
# ---------------------------------------------------------------------------

def load_data():
    """
    Load the WDI panel and split into train/test by country.

    Returns:
        (X_train, X_test, y_train, y_test, feature_info)

    feature_info is a dict with:
        - "numeric": list of numeric feature column names
        - "categorical": list of categorical feature column names
        - "country_train": list of training country codes
        - "country_test": list of test country codes
        - "all_features": list of all feature column names (excl. target and economy/year)
    """
    if not os.path.exists(PANEL_FILE):
        print("Error: data not found. Run `uv run prepare.py` first.")
        sys.exit(1)

    panel = pd.read_parquet(PANEL_FILE)

    # Identify feature columns (exclude target, economy code, year)
    exclude_cols = {TARGET, 'economy', 'year', TREATMENT_VAR}
    feature_cols = [c for c in panel.columns if c not in exclude_cols]

    feature_info = {
        "numeric": feature_cols,  # All WDI indicators are numeric
        "categorical": [],         # No categorical features in raw WDI
        "all_features": feature_cols,
    }

    # Split countries into train/test
    countries = panel['economy'].unique()
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(countries)
    n_test = max(1, int(len(countries) * TEST_SIZE))
    test_countries = sorted(countries[:n_test])
    train_countries = sorted(countries[n_test:])

    feature_info["country_train"] = train_countries
    feature_info["country_test"] = test_countries

    train_mask = panel['economy'].isin(train_countries)
    test_mask = panel['economy'].isin(test_countries)

    # Drop rows where ALL features are NaN
    train_panel = panel[train_mask].dropna(subset=[TARGET]).copy()
    test_panel = panel[test_mask].dropna(subset=[TARGET]).copy()

    X_train = train_panel[feature_cols]
    X_test = test_panel[feature_cols]
    y_train = train_panel[TARGET]
    y_test = test_panel[TARGET]

    return X_train, X_test, y_train, y_test, feature_info


def evaluate_prediction(y_true, y_pred):
    """
    Evaluate prediction accuracy on held-out data.

    Args:
        y_true: array-like of true values
        y_pred: array-like of predicted values

    Returns:
        dict with test_rmse, test_r2, test_mae
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # Remove NaN predictions
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    residuals = y_true - y_pred
    test_rmse = np.sqrt(np.mean(residuals ** 2))
    test_mae = np.mean(np.abs(residuals))

    # R-squared
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    test_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "test_rmse": float(test_rmse),
        "test_r2": float(test_r2),
        "test_mae": float(test_mae),
    }


def evaluate_causal(results_df, coef_col="coef", pvalue_col="pvalue", expected_sign=1):
    """
    Evaluate causal inference robustness across multiple specifications.

    Args:
        results_df: DataFrame with one row per specification, containing at least:
            - coef_col: coefficient of the treatment variable
            - pvalue_col: p-value of the treatment variable
        coef_col: name of the coefficient column
        pvalue_col: name of the p-value column
        expected_sign: +1 if positive effect expected, -1 if negative

    Returns:
        dict with robustness_score, coef_mean, coef_std, frac_significant
    """
    results_df = results_df.dropna(subset=[coef_col, pvalue_col])

    if len(results_df) == 0:
        return {
            "robustness_score": 0.0,
            "coef_mean": 0.0,
            "coef_std": 0.0,
            "frac_significant": 0.0,
            "n_specifications": 0,
        }

    coefs = results_df[coef_col].values
    pvalues = results_df[pvalue_col].values

    # Robustness: fraction of specifications with significant coefficient in expected direction
    significant = (pvalues < 0.05) & (np.sign(coefs) == expected_sign)
    robustness_score = float(np.mean(significant))

    coef_mean = float(np.mean(coefs))
    coef_std = float(np.std(coefs))
    frac_significant = float(np.mean(pvalues < 0.05))

    return {
        "robustness_score": robustness_score,
        "coef_mean": coef_mean,
        "coef_std": coef_std,
        "frac_significant": frac_significant,
        "n_specifications": len(results_df),
    }


def get_feature_info():
    """
    Return metadata about features without loading full data.

    Returns:
        dict with "numeric", "categorical", "all_features" lists
    """
    if not os.path.exists(PANEL_FILE):
        print("Error: data not found. Run `uv run prepare.py` first.")
        sys.exit(1)

    panel = pd.read_parquet(PANEL_FILE)
    exclude_cols = {TARGET, 'economy', 'year', TREATMENT_VAR}
    feature_cols = [c for c in panel.columns if c not in exclude_cols]

    return {
        "numeric": feature_cols,
        "categorical": [],
        "all_features": feature_cols,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare WDI data for quanti-autoresearch")
    parser.add_argument(
        "--years",
        type=str,
        default=f"{YEAR_START}-{YEAR_END}",
        help="Year range (e.g. 2000-2019)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if data exists",
    )
    args = parser.parse_args()

    parts = args.years.split("-")
    ys = int(parts[0])
    ye = int(parts[1]) if len(parts) > 1 else ys

    print(f"Cache directory: {CACHE_DIR}")
    print()

    download_data(year_start=ys, year_end=ye, force=args.force)
    print()

    # Quick summary
    if os.path.exists(PANEL_FILE):
        panel = pd.read_parquet(PANEL_FILE)
        print(f"Panel shape: {panel.shape}")
        print(f"Countries: {panel['economy'].nunique()}")
        print(f"Years: {panel['year'].min()}-{panel['year'].max()}")
        print(f"Target ({TARGET}): mean={panel[TARGET].mean():.3f}, std={panel[TARGET].std():.3f}")
        print(f"Columns: {panel.columns.tolist()}")
        print()
        print("Done! Ready to run experiments.")
