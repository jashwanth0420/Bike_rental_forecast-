"""Leakage-free feature engineering at the 23:00 (Day D-1) forecast origin.

Strict causality contract:
When forecasting all 24 hours (00:00..23:00) of target Day D, the forecast origin
is Day D-1 at 23:00. Only:
  1. Deterministic calendar attributes of Day D,
  2. Observed rental counts strictly from Day D-1 and earlier, and
  3. Observed weather strictly from Day D-1 and earlier
are permitted as model inputs. Target-day observed weather and target-day rentals
are never accessed.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

# Semantic feature groups used for model-faithful, jargon-free operator explanations
FEATURE_GROUPS: Dict[str, List[str]] = {
    "recent_demand": [
        "lag_24",
        "lag_48",
        "lag_168",
        "roll_7d_same_hr_mean",
        "roll_7d_same_hr_std",
        "roll_14d_same_hr_mean",
        "same_dow_4w_same_hr_mean",
        "prev_day_total",
        "prev_day_mean",
        "prev_day_max",
        "recent_trend_ratio",
    ],
    "time_of_day": [
        "hr",
        "hr_sin",
        "hr_cos",
    ],
    "calendar_day_type": [
        "weekday",
        "dow_sin",
        "dow_cos",
        "workingday",
        "holiday",
    ],
    "expected_weather": [
        "temp_lag24",
        "atemp_lag24",
        "hum_lag24",
        "windspeed_lag24",
        "weathersit_lag24",
        "temp_change_24h",
        "prev_day_temp_mean",
        "prev_day_hum_mean",
        "prev_day_bad_weather_hours",
    ],
    "seasonal_baseline": [
        "season",
        "mnth",
        "yr",
    ],
}

FEATURE_SETS: Dict[str, List[str]] = {
    "compact": [
        "hr",
        "hr_sin",
        "hr_cos",
        "weekday",
        "dow_sin",
        "dow_cos",
        "workingday",
        "holiday",
        "season",
        "mnth",
        "yr",
        "lag_24",
        "lag_168",
        "temp_lag24",
        "hum_lag24",
        "weathersit_lag24",
    ],
    "medium": [
        "hr",
        "hr_sin",
        "hr_cos",
        "weekday",
        "dow_sin",
        "dow_cos",
        "workingday",
        "holiday",
        "season",
        "mnth",
        "yr",
        "lag_24",
        "lag_48",
        "lag_168",
        "roll_7d_same_hr_mean",
        "roll_7d_same_hr_std",
        "prev_day_total",
        "prev_day_mean",
        "temp_lag24",
        "atemp_lag24",
        "hum_lag24",
        "windspeed_lag24",
        "weathersit_lag24",
        "temp_change_24h",
    ],
    "extended": [
        "hr",
        "hr_sin",
        "hr_cos",
        "weekday",
        "dow_sin",
        "dow_cos",
        "workingday",
        "holiday",
        "season",
        "mnth",
        "yr",
        "lag_24",
        "lag_48",
        "lag_168",
        "roll_7d_same_hr_mean",
        "roll_7d_same_hr_std",
        "roll_14d_same_hr_mean",
        "same_dow_4w_same_hr_mean",
        "prev_day_total",
        "prev_day_mean",
        "prev_day_max",
        "recent_trend_ratio",
        "temp_lag24",
        "atemp_lag24",
        "hum_lag24",
        "windspeed_lag24",
        "weathersit_lag24",
        "temp_change_24h",
        "prev_day_temp_mean",
        "prev_day_hum_mean",
        "prev_day_bad_weather_hours",
    ],
}


def build_forecast_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct strictly causal forecast-origin features for each hourly row.

    Every lagged demand and weather feature for Day D uses only rows from Day D-1
    or earlier. Target-day observed weather and target-day demand are never used
    as inputs.
    """
    out = df.sort_values("timestamp").reset_index(drop=True).copy()

    # 1. Deterministic calendar features for target Day D
    out["hr_sin"] = np.sin(2.0 * np.pi * out["hr"] / 24.0)
    out["hr_cos"] = np.cos(2.0 * np.pi * out["hr"] / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["weekday"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["weekday"] / 7.0)

    # 2. Historical demand lags (minimum shift >= 24h guarantees Day D-1 or earlier)
    cnt = out["cnt"].astype(float)
    out["lag_24"] = cnt.shift(24)
    out["lag_48"] = cnt.shift(48)
    out["lag_168"] = cnt.shift(168)

    # Same-hour rolling statistics over past 7 and 14 days (strictly <= D-1)
    same_hr_past_7 = [cnt.shift(24 * d) for d in range(1, 8)]
    same_hr_7_df = pd.concat(same_hr_past_7, axis=1)
    out["roll_7d_same_hr_mean"] = same_hr_7_df.mean(axis=1)
    out["roll_7d_same_hr_std"] = same_hr_7_df.std(axis=1).fillna(0.0)

    same_hr_past_14 = [cnt.shift(24 * d) for d in range(1, 15)]
    out["roll_14d_same_hr_mean"] = pd.concat(same_hr_past_14, axis=1).mean(axis=1)

    same_dow_4w = [cnt.shift(168 * w) for w in range(1, 5)]
    out["same_dow_4w_same_hr_mean"] = pd.concat(same_dow_4w, axis=1).mean(axis=1)

    # Daily aggregates from Day D-1 (mapped onto Day D by shifting daily stats +1 day)
    daily_stats = (
        out.groupby("dteday", sort=True)
        .agg(
            day_total=("cnt", "sum"),
            day_mean=("cnt", "mean"),
            day_max=("cnt", "max"),
            day_temp_mean=("temp", "mean"),
            day_hum_mean=("hum", "mean"),
            day_bad_weather_hours=("weathersit", lambda s: int((s >= 3).sum())),
        )
        .sort_index()
    )
    prev_day_stats = daily_stats.shift(1).rename(
        columns={
            "day_total": "prev_day_total",
            "day_mean": "prev_day_mean",
            "day_max": "prev_day_max",
            "day_temp_mean": "prev_day_temp_mean",
            "day_hum_mean": "prev_day_hum_mean",
            "day_bad_weather_hours": "prev_day_bad_weather_hours",
        }
    )
    out = out.merge(prev_day_stats, on="dteday", how="left")

    # Trend ratio: yesterday's same-hour vs 7-day same-hour average (safe division)
    denom = out["roll_7d_same_hr_mean"].clip(lower=5.0)
    out["recent_trend_ratio"] = out["lag_24"] / denom

    # 3. Forecast-time weather inputs (strictly Day D-1 observed weather, never Day D)
    out["temp_lag24"] = out["temp"].shift(24)
    out["atemp_lag24"] = out["atemp"].shift(24)
    out["hum_lag24"] = out["hum"].shift(24)
    out["windspeed_lag24"] = out["windspeed"].shift(24)
    out["weathersit_lag24"] = out["weathersit"].shift(24)
    out["temp_change_24h"] = out["temp"].shift(24) - out["temp"].shift(48)

    return out


def get_feature_columns(feature_set: str = "extended") -> List[str]:
    """Return the ordered list of leakage-free feature column names."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Choose from {list(FEATURE_SETS)}.")
    return list(FEATURE_SETS[feature_set])
