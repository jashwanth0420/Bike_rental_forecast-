"""Tests for data loading, continuous hourly reindexing, and chronological splitting."""

import pandas as pd

from src.data_loader import TEST_HOURS, load_raw_hourly, split_train_test


def test_continuous_hourly_grid_and_schema():
    df = load_raw_hourly("data/hour.csv")
    assert not df.empty
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].is_unique
    assert (df["cnt"] >= 0).all()
    assert not df["cnt"].isna().any()
    assert not df[["temp", "atemp", "hum", "windspeed", "weathersit"]].isna().any().any()

    diffs = df["timestamp"].diff().dropna()
    assert (diffs == pd.Timedelta(hours=1)).all()


def test_train_test_split_is_strictly_28_days():
    df = load_raw_hourly("data/hour.csv")
    train_val, test = split_train_test(df, test_days=28)

    assert len(test) == TEST_HOURS
    assert test["dteday"].nunique() == 28
    assert train_val["timestamp"].max() < test["timestamp"].min()
    assert len(train_val) + len(test) == len(df)
