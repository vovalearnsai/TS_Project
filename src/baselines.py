"""Baseline forecasting methods: naive, seasonal naive, rolling mean."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

import config


def naive_forecast(
    df: pd.DataFrame,
    horizon: int,
    group_col: str = "series_id",
    target_col: str = "sales",
) -> pd.DataFrame:
    """
    Naive baseline: predict the last known value.
    y_pred(t+h) = y(t)
    """
    data = df.copy()
    data[f"target_h{horizon}"] = data.groupby(group_col)[target_col].shift(-horizon)
    data["y_pred"] = data[target_col]  # current value as forecast

    out = data[["date", group_col, f"target_h{horizon}", "y_pred"]].dropna().copy()
    out = out[out["date"] >= config.TEST_START].copy()
    return out


def seasonal_naive_forecast(
    df: pd.DataFrame,
    horizon: int,
    season_length: int = 7,
    group_col: str = "series_id",
    target_col: str = "sales",
) -> pd.DataFrame:
    """
    Seasonal naive: predict using the value from the same weekday one season ago.

    The target is y(t+h). The seasonal naive predicts:
        y_hat(t+h) = y(t+h - season_length)

    Since we align everything to row at time t:
        target  = sales.shift(-h)           → y(t+h)
        y_pred  = sales.shift(-(h - S))     → y(t + h - S)

    When h >= S this means shift(-(h-S)) which is a look-back of (h-S) steps
    into the future from t — but that value is known at time t only if h-S <= 0,
    i.e. h <= S.

    For h > S we use the last full-season-ago value that is available at time t:
        y_hat(t+h) = y(t + h - k*S)  where k = ceil(h / S)
    """
    data = df.copy()
    data[f"target_h{horizon}"] = data.groupby(group_col)[target_col].shift(-horizon)

    # Number of full seasons to go back so the reference point is at or before t
    k = int(np.ceil(horizon / season_length))
    lag = k * season_length - horizon  # lag >= 0, so shift(lag) looks into the past

    data["y_pred"] = data.groupby(group_col)[target_col].shift(lag)

    out = data[["date", group_col, f"target_h{horizon}", "y_pred"]].dropna().copy()
    out = out[out["date"] >= config.TEST_START].copy()
    return out


def rolling_mean_forecast(
    df: pd.DataFrame,
    horizon: int,
    window: int = 7,
    group_col: str = "series_id",
    target_col: str = "sales",
) -> pd.DataFrame:
    """
    Rolling-mean baseline: predict the rolling average of the last *window* days.
    """
    data = df.copy()
    data[f"target_h{horizon}"] = data.groupby(group_col)[target_col].shift(-horizon)
    data["y_pred"] = data.groupby(group_col)[target_col].transform(
        lambda s: s.rolling(window, min_periods=1).mean()
    )

    out = data[["date", group_col, f"target_h{horizon}", "y_pred"]].dropna().copy()
    out = out[out["date"] >= config.TEST_START].copy()
    return out
