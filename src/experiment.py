"""Experiment runner: baselines + CatBoost with different feature sets."""

import sys
from pathlib import Path

import pandas as pd

_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

import config
from src.features import make_feature_set
from src.model import fit_catboost
from src.baselines import naive_forecast, seasonal_naive_forecast, rolling_mean_forecast
from src.evaluation import evaluate_predictions, evaluate_per_series
from src.seasonality import seasonality_by_series


def _run_baselines(df: pd.DataFrame) -> list[dict]:
    """Evaluate all baselines across all horizons."""
    rows: list[dict] = []

    for horizon in config.HORIZONS:
        # Naive
        pred = naive_forecast(df, horizon)
        target_col = f"target_h{horizon}"
        m = evaluate_predictions(pred, target_col)
        rows.append({"model": "naive", "feature_set": "-", "horizon": horizon, **m})

        # Seasonal naive (weekly)
        pred = seasonal_naive_forecast(df, horizon, season_length=7)
        m = evaluate_predictions(pred, target_col)
        rows.append({"model": "seasonal_naive_7", "feature_set": "-", "horizon": horizon, **m})

        # Rolling mean 7
        pred = rolling_mean_forecast(df, horizon, window=7)
        m = evaluate_predictions(pred, target_col)
        rows.append({"model": "rolling_mean_7", "feature_set": "-", "horizon": horizon, **m})

        # Rolling mean 28
        pred = rolling_mean_forecast(df, horizon, window=28)
        m = evaluate_predictions(pred, target_col)
        rows.append({"model": "rolling_mean_28", "feature_set": "-", "horizon": horizon, **m})

    return rows


def _run_catboost_experiments(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Run CatBoost with every feature set × every horizon."""
    agg_rows: list[dict] = []
    per_series_rows: list[dict] = []

    for fs_name, fs_kwargs in config.FEATURE_SETS.items():
        for horizon in config.HORIZONS:
            print(f"  CatBoost | {fs_name} | h={horizon} ... ", end="", flush=True)

            df_feat, feat_cols, target_col = make_feature_set(df, horizon, **fs_kwargs)
            use_cal = fs_kwargs.get("use_calendar", False)

            try:
                _model, pred_df, mae = fit_catboost(
                    df_feat, feat_cols, target_col, use_calendar=use_cal
                )
            except ValueError as exc:
                print(f"SKIP ({exc})")
                continue

            m = evaluate_predictions(pred_df, target_col)
            agg_rows.append({
                "model": "catboost",
                "feature_set": fs_name,
                "horizon": horizon,
                **m,
            })

            # Per-series metrics (for seasonality-strength analysis)
            ps = evaluate_per_series(pred_df, target_col)
            ps["model"] = "catboost"
            ps["feature_set"] = fs_name
            ps["horizon"] = horizon
            per_series_rows.append(ps)

            print(f"MAE={m['mae']:.3f}")

    return agg_rows, per_series_rows


def run_all_experiments(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Main entry point.

    Returns
    -------
    metrics_agg : pd.DataFrame
        Aggregated metrics (one row per model × feature_set × horizon).
    metrics_per_series : pd.DataFrame
        Per-series metrics for CatBoost experiments.
    seasonality_df : pd.DataFrame
        Seasonality strength per series.
    """
    print("=" * 60)
    print("Computing seasonality strength …")
    seasonality_df = seasonality_by_series(df)
    print(seasonality_df.to_string(index=False))
    print()

    print("Running baselines …")
    baseline_rows = _run_baselines(df)
    print(f"  {len(baseline_rows)} baseline results collected.")
    print()

    print("Running CatBoost experiments …")
    catboost_rows, per_series_parts = _run_catboost_experiments(df)
    print(f"  {len(catboost_rows)} CatBoost results collected.")
    print("=" * 60)

    metrics_agg = pd.DataFrame(baseline_rows + catboost_rows)

    if per_series_parts:
        metrics_per_series = pd.concat(per_series_parts, ignore_index=True)
    else:
        metrics_per_series = pd.DataFrame()

    return metrics_agg, metrics_per_series, seasonality_df
