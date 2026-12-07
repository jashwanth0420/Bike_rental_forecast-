"""Data ingestion, continuous hourly reindexing, and strict chronological train/test splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

TEST_DAYS = 28
HOURS_PER_DAY = 24
TEST_HOURS = TEST_DAYS * HOURS_PER_DAY

REQUIRED_RAW_COLUMNS = {
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "cnt",
}


def _compute_season(month: pd.Series) -> pd.Series:
    """Map month (1..12) to UCI season code (1:winter, 2:spring, 3:summer, 4:fall)."""
    return pd.Series(
        np.select(
            [month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8])],
            [1, 2, 3],
            default=4,
        ),
        index=month.index,
        dtype=int,
    )


def load_raw_hourly(csv_path: str | Path = "data/hour.csv") -> pd.DataFrame:
    """Load UCI Bike Sharing hourly data and reindex to a continuous hourly grid.

    Missing hours in the raw UCI CSV correspond to hours with zero recorded rentals.
    Calendar columns are derived deterministically from the timestamp and daily
    holiday flags; weather columns are forward-filled (never backward-filled) to
    prevent future data leakage.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")

    raw = pd.read_csv(path)
    missing_cols = REQUIRED_RAW_COLUMNS - set(raw.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {sorted(missing_cols)}")

    raw["timestamp"] = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    raw = raw.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).set_index("timestamp")

    full_index = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
    df = raw.reindex(full_index)
    df.index.name = "timestamp"

    df["is_missing_hour"] = df["cnt"].isna()

    # Zero-fill rental counts for missing hours
    for col in ("cnt", "casual", "registered"):
        if col in df.columns:
            df[col] = df[col].fillna(0.0).astype(float)

    # Deterministic calendar attributes
    df["dteday"] = df.index.strftime("%Y-%m-%d")
    df["hr"] = df.index.hour
    df["yr"] = (df.index.year - 2011).astype(int)
    df["mnth"] = df.index.month.astype(int)
    # UCI weekday convention: 0 = Sunday, 1 = Monday, ..., 6 = Saturday
    df["weekday"] = ((df.index.dayofweek + 1) % 7).astype(int)
    df["season"] = df["season"].ffill().fillna(_compute_season(df["mnth"])).astype(int)

    # Holiday is a known calendar property of the date
    day_holiday = df.groupby("dteday")["holiday"].transform("max").fillna(0).astype(int)
    df["holiday"] = day_holiday
    is_weekend = df["weekday"].isin([0, 6])
    df["workingday"] = ((df["holiday"] == 0) & (~is_weekend)).astype(int)

    # Weather columns: forward-fill only (never backfill) to preserve causality
    for wcol in ("weathersit", "temp", "atemp", "hum", "windspeed"):
        df[wcol] = df[wcol].ffill()

    df["weathersit"] = df["weathersit"].astype(int)

    return df.reset_index()


def split_train_test(
    df: pd.DataFrame,
    test_days: int = TEST_DAYS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split continuous hourly dataframe into chronological train/val and test sets."""
    test_hours = test_days * HOURS_PER_DAY
    if len(df) <= test_hours:
        raise ValueError(f"Dataset length ({len(df)}) must exceed test_hours ({test_hours}).")

    split_idx = len(df) - test_hours
    train_val = df.iloc[:split_idx].copy().reset_index(drop=True)
    test = df.iloc[split_idx:].copy().reset_index(drop=True)
    return train_val, test
