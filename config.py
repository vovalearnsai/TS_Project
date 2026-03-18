"""Experiment configuration — all hyperparameters in one place."""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "train.csv"
RESULTS_DIR = PROJECT_DIR / "results"

# ── Data selection ───────────────────────────────────────────────────────
STORE_ID = 1
ITEM_IDS = list(range(1, 11))  # 10 time series

# ── Train / test split ──────────────────────────────────────────────────
TRAIN_END = "2016-12-31"
TEST_START = "2017-01-01"

# ── Forecasting horizons ────────────────────────────────────────────────
HORIZONS = [1, 7, 14, 28]

# ── Lag features ─────────────────────────────────────────────────────────
BASE_LAGS = [1, 2, 3, 4, 5, 6]
SEASONAL_LAGS = [7, 14, 21, 28]

# ── Fourier features ────────────────────────────────────────────────────
FOURIER_PERIOD = 365.25
FOURIER_ORDER = 3

# ── Weekly Fourier (for weekly seasonality) ─────────────────────────────
FOURIER_PERIOD_WEEK = 7
FOURIER_ORDER_WEEK = 3

# ── Seasonality measurement ─────────────────────────────────────────────
STL_PERIOD = 7  # weekly seasonality period for STL

# ── CatBoost parameters ─────────────────────────────────────────────────
CATBOOST_PARAMS = {
    "iterations": 500,
    "learning_rate": 0.05,
    "depth": 6,
    "loss_function": "MAE",
    "eval_metric": "MAE",
    "verbose": False,
    "random_seed": 42,
    "allow_writing_files": False,
}

# ── Feature set definitions ─────────────────────────────────────────────
FEATURE_SETS = {
    "lags_only": dict(
        use_base_lags=True,
        use_seasonal_lags=False,
        use_calendar=False,
        use_fourier=False,
    ),
    "lags+seasonal": dict(
        use_base_lags=True,
        use_seasonal_lags=True,
        use_calendar=False,
        use_fourier=False,
    ),
    "lags+calendar": dict(
        use_base_lags=True,
        use_seasonal_lags=False,
        use_calendar=True,
        use_fourier=False,
    ),
    "lags+fourier": dict(
        use_base_lags=True,
        use_seasonal_lags=False,
        use_calendar=False,
        use_fourier=True,
    ),
    # ── at least two combinations ────────────────────────────────────
    "lags+seasonal+calendar": dict(
        use_base_lags=True,
        use_seasonal_lags=True,
        use_calendar=True,
        use_fourier=False,
    ),
    "lags+seasonal+fourier": dict(
        use_base_lags=True,
        use_seasonal_lags=True,
        use_calendar=False,
        use_fourier=True,
    ),
    "all_features": dict(
        use_base_lags=True,
        use_seasonal_lags=True,
        use_calendar=True,
        use_fourier=True,
    ),
}
