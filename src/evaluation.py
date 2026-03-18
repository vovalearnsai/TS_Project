"""Evaluation metrics: MAE, sMAPE, RMSE."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def mae_score(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str = "y_pred",
) -> float:
    data = df[[target_col, pred_col]].dropna()
    return mean_absolute_error(data[target_col], data[pred_col])


def rmse_score(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str = "y_pred",
) -> float:
    data = df[[target_col, pred_col]].dropna()
    return float(np.sqrt(mean_squared_error(data[target_col], data[pred_col])))


def smape_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error (0–100 scale)."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


def evaluate_predictions(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str = "y_pred",
) -> dict[str, float]:
    """Return a dict with MAE, RMSE, sMAPE."""
    data = df[[target_col, pred_col]].dropna()
    y_true = data[target_col].values
    y_pred = data[pred_col].values
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "smape": smape_score(y_true, y_pred),
    }


def evaluate_per_series(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str = "y_pred",
    group_col: str = "series_id",
) -> pd.DataFrame:
    """Compute metrics per series."""
    rows = []
    for sid, grp in df.groupby(group_col):
        m = evaluate_predictions(grp, target_col, pred_col)
        m[group_col] = sid
        rows.append(m)
    return pd.DataFrame(rows)
