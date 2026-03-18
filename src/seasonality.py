"""Seasonality strength measurement via STL decomposition."""

import sys
from pathlib import Path

import pandas as pd
from statsmodels.tsa.seasonal import STL

_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

import config


def compute_seasonality_strength(series: pd.Series, period: int = 7) -> float:
    """
    Seasonality strength as defined by Wang, Smith & Hyndman (2006):
        F_s = max(0, 1 - Var(R) / Var(S + R))
    where S is the seasonal component and R is the residual from STL.
    """
    stl = STL(series, period=period, robust=True)
    res = stl.fit()

    seasonal = res.seasonal
    resid = res.resid

    denom = (seasonal + resid).var()
    if denom == 0:
        return 0.0

    return max(0.0, 1.0 - resid.var() / denom)


def seasonality_by_series(
    df: pd.DataFrame,
    period: int | None = None,
) -> pd.DataFrame:
    """
    Compute seasonality strength for every series and split into
    'strong' / 'weak' groups by the median.
    """
    if period is None:
        period = config.STL_PERIOD

    rows = []
    for sid, group in df.groupby("series_id"):
        strength = compute_seasonality_strength(
            group["sales"].reset_index(drop=True), period=period
        )
        rows.append({"series_id": sid, "seasonality_strength": round(strength, 4)})

    result = pd.DataFrame(rows).sort_values("seasonality_strength", ascending=False)
    median_strength = result["seasonality_strength"].median()

    result["seasonality_group"] = result["seasonality_strength"].apply(
        lambda x: "strong" if x >= median_strength else "weak"
    )
    return result.reset_index(drop=True)
