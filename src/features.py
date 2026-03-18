"""Feature engineering: lags, calendar, Fourier features."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

import config


# ── Lag features ─────────────────────────────────────────────────────────

def add_lag_features(
    df: pd.DataFrame,
    lags: list[int],
    target_col: str = "sales",
    group_col: str = "series_id",
) -> pd.DataFrame:
    """Add lag columns grouped by *group_col*."""
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(group_col)[target_col].shift(lag)
    return df


# ── Fourier features ────────────────────────────────────────────────────

def add_fourier_features(
    df: pd.DataFrame,
    date_col: str = "date",
    period: float | None = None,
    order: int | None = None,
    prefix: str = "fourier",
) -> pd.DataFrame:
    """Sine / cosine pairs for a given period."""
    df = df.copy()
    if period is None:
        period = config.FOURIER_PERIOD
    if order is None:
        order = config.FOURIER_ORDER

    t = (df[date_col] - df[date_col].min()).dt.days.values.astype(float)

    for k in range(1, order + 1):
        df[f"{prefix}_sin_{k}"] = np.sin(2 * np.pi * k * t / period)
        df[f"{prefix}_cos_{k}"] = np.cos(2 * np.pi * k * t / period)
    return df


# ── Target column ────────────────────────────────────────────────────────

def add_target(
    df: pd.DataFrame,
    horizon: int,
    target_col: str = "sales",
    group_col: str = "series_id",
) -> pd.DataFrame:
    """Shift target by *-horizon* to create the prediction target."""
    df = df.copy()
    df[f"target_h{horizon}"] = df.groupby(group_col)[target_col].shift(-horizon)
    return df


# ── Assemble a feature set ──────────────────────────────────────────────

def make_feature_set(
    df: pd.DataFrame,
    horizon: int,
    use_base_lags: bool = True,
    use_seasonal_lags: bool = False,
    use_calendar: bool = False,
    use_fourier: bool = False,
) -> tuple[pd.DataFrame, list[str], str]:
    """
    Build features according to the requested combination and return
    (dataframe, feature_columns, target_column).
    """
    df = df.copy()

    # ── lags ──
    lags: list[int] = []
    if use_base_lags:
        lags += config.BASE_LAGS
    if use_seasonal_lags:
        lags += config.SEASONAL_LAGS

    if lags:
        df = add_lag_features(df, lags)

    # ── Fourier (yearly + weekly) ──
    if use_fourier:
        df = add_fourier_features(
            df,
            period=config.FOURIER_PERIOD,
            order=config.FOURIER_ORDER,
            prefix="fourier_y",
        )
        df = add_fourier_features(
            df,
            period=config.FOURIER_PERIOD_WEEK,
            order=config.FOURIER_ORDER_WEEK,
            prefix="fourier_w",
        )


    df = add_target(df, horizon)

    # ── collect feature column names ──
    feature_cols: list[str] = ["series_id"]

    if use_base_lags:
        feature_cols += [f"lag_{lag}" for lag in config.BASE_LAGS]
    if use_seasonal_lags:
        feature_cols += [f"lag_{lag}" for lag in config.SEASONAL_LAGS]

    if use_calendar:
        feature_cols += ["day_of_week", "month", "weekofyear", "is_weekend", "day_of_month"]

    if use_fourier:
        for k in range(1, config.FOURIER_ORDER + 1):
            feature_cols += [f"fourier_y_sin_{k}", f"fourier_y_cos_{k}"]
        for k in range(1, config.FOURIER_ORDER_WEEK + 1):
            feature_cols += [f"fourier_w_sin_{k}", f"fourier_w_cos_{k}"]

    target_col = f"target_h{horizon}"
    return df, feature_cols, target_col
