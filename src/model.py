"""CatBoost global model: train, predict, evaluate."""

import sys
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor

_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

import config


def time_split(df: pd.DataFrame, date_col: str = "date"):
    """Split into train / test by date."""
    train_df = df[df[date_col] <= config.TRAIN_END].copy()
    test_df = df[df[date_col] >= config.TEST_START].copy()
    return train_df, test_df


def fit_catboost(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    use_calendar: bool = False,
) -> tuple[CatBoostRegressor, pd.DataFrame, float]:
    """
    Train a CatBoost model on the train split and return
    (model, predictions_df, mae_on_test).
    """
    keep_cols = ["date"] + feature_cols + [target_col]
    # Ensure no duplicates in column list
    keep_cols = list(dict.fromkeys(keep_cols))
    data = df[keep_cols].dropna().copy()

    train_df, test_df = time_split(data)

    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError("Train or test split is empty after dropping NaN rows.")

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    # Categorical features for CatBoost
    cat_features = ["series_id"]
    if use_calendar:
        cat_features += ["day_of_week", "month", "weekofyear", "is_weekend", "day_of_month"]
    # Keep only those that are actually in feature_cols
    cat_features = [c for c in cat_features if c in feature_cols]

    model = CatBoostRegressor(**config.CATBOOST_PARAMS)
    model.fit(X_train, y_train, cat_features=cat_features)

    y_pred = model.predict(X_test)

    pred_df = test_df[["date", "series_id", target_col]].copy()
    pred_df["y_pred"] = y_pred

    from src.evaluation import evaluate_predictions

    metrics = evaluate_predictions(pred_df, target_col)

    return model, pred_df, metrics["mae"]
