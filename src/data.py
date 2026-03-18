"""Data loading and preparation utilities."""

import sys
from pathlib import Path

import pandas as pd

# Ensure the project root is on sys.path so `import config` works
_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

import config


def load_data() -> pd.DataFrame:
    """Read the raw CSV and parse dates."""
    df = pd.read_csv(config.DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to the selected store/items and add calendar columns."""
    df = df[
        (df["store"] == config.STORE_ID) & (df["item"].isin(config.ITEM_IDS))
    ].copy()

    df["series_id"] = "item_" + df["item"].astype(str)
    df = df[["date", "series_id", "sales"]].sort_values(["series_id", "date"]).reset_index(drop=True)

    # Calendar features (always computed; used only when requested)
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["day_of_month"] = df["date"].dt.day

    return df
