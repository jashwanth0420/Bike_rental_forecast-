"""Leakage and causality tests for forecast-origin feature engineering."""

import numpy as np
import pandas as pd

from src.data_loader import load_raw_hourly, split_train_test
from src.leakage_guard import build_forecast_features, get_feature_columns


def test_poison_target_day_causes_zero_feature_change():
    """Corrupting target day D's actuals and observed weather must not alter Day D's inputs."""
    df = load_raw_hourly("data/hour.csv")
    _, test = split_train_test(df, test_days=28)
    target_day = test["dteday"].iloc[10]

    clean_features = build_forecast_features(df)

    poisoned_df = df.copy()
    mask = poisoned_df["dteday"] == target_day
    poisoned_df.loc[mask, "cnt"] = 999999.0
    poisoned_df.loc[mask, "temp"] = 99.0
    poisoned_df.loc[mask, "atemp"] = 99.0
    poisoned_df.loc[mask, "hum"] = 99.0
    poisoned_df.loc[mask, "windspeed"] = 99.0
    poisoned_df.loc[mask, "weathersit"] = 4

    poisoned_features = build_forecast_features(poisoned_df)

    feature_cols = get_feature_columns("extended")
    clean_day = clean_features.loc[clean_features["dteday"] == target_day, feature_cols].reset_index(drop=True)
    poisoned_day = poisoned_features.loc[poisoned_features["dteday"] == target_day, feature_cols].reset_index(drop=True)

    pd.testing.assert_frame_equal(clean_day, poisoned_day)


def test_feature_generation_is_deterministic():
    df = load_raw_hourly("data/hour.csv")
    f1 = build_forecast_features(df)
    f2 = build_forecast_features(df)
    cols = get_feature_columns("extended")
    np.testing.assert_allclose(f1[cols].fillna(-999).values, f2[cols].fillna(-999).values)
