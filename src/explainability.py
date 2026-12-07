"""Model-faithful, plain-language explainability engine (TreeSHAP + Baseline decomposition)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import shap

from src.leakage_guard import FEATURE_GROUPS
from src.models.ml_forecaster import LightGBMForecaster

# Plain-language labels (strictly no raw feature names like hum or lag_168)
GROUP_LABELS: Dict[str, str] = {
    "recent_demand": "recent ridership momentum over the past 1–2 weeks",
    "time_of_day": "typical time-of-day commute and activity rhythm",
    "calendar_day_type": "day-type schedule (workday vs. weekend or holiday)",
    "expected_weather": "expected weather conditions from latest observations",
    "seasonal_baseline": "seasonal and year-over-year ridership level",
}


@dataclass
class PeakExplanation:
    hour: int
    hour_label: str
    predicted_rentals: float
    typical_hour_rentals: float
    summary: str


@dataclass
class DayExplanation:
    model_name: str
    predicted_total: float
    typical_comparable_total: float
    day_summary: str
    group_contributions: Dict[str, float]
    peak_explanations: List[PeakExplanation]


def _fmt_hour(hr: int) -> str:
    if hr == 0:
        return "12:00 AM"
    if hr < 12:
        return f"{hr}:00 AM"
    if hr == 12:
        return "12:00 PM"
    return f"{hr - 12}:00 PM"


def _signed_rentals(val: float) -> str:
    rounded = int(round(abs(val)))
    if val >= 0:
        return f"about +{rounded:,} more rentals"
    return f"about {rounded:,} fewer rentals"


WEATHER_CONDITION_LABELS: Dict[int, str] = {
    1: "Clear / Partly Cloudy",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Snow",
}


def get_physical_weather_metrics(day_df: pd.DataFrame) -> Dict[str, object]:
    """Convert UCI normalized prior-day weather inputs into physical units (°C, %, km/h)."""
    temp_c = float(day_df["temp_lag24"].mean() * 41.0)
    temp_min_c = float(day_df["temp_lag24"].min() * 41.0)
    temp_max_c = float(day_df["temp_lag24"].max() * 41.0)
    hum_pct = float(day_df["hum_lag24"].mean() * 100.0)
    wind_kmh = float(day_df["windspeed_lag24"].mean() * 67.0)
    worst_ws = int(day_df["weathersit_lag24"].max())
    return {
        "temp_c": round(temp_c, 1),
        "temp_min_c": round(temp_min_c, 1),
        "temp_max_c": round(temp_max_c, 1),
        "hum_pct": int(round(hum_pct)),
        "wind_kmh": round(wind_kmh, 1),
        "condition": WEATHER_CONDITION_LABELS.get(worst_ws, "Clear / Partly Cloudy"),
    }


class ForecastExplainer:
    """Generates model-faithful natural-language explanations for both ML and Baseline models."""

    def __init__(self, ml_model: LightGBMForecaster, train_val_df: pd.DataFrame):
        self.ml_model = ml_model
        self.feature_cols = ml_model.feature_cols
        self.explainer = shap.TreeExplainer(ml_model.model)

        # Empirical comparable-day baselines from historical data (grouped by workingday & season)
        daily = (
            train_val_df.groupby(["dteday", "season", "workingday"], as_index=False)["cnt"]
            .sum()
            .rename(columns={"cnt": "daily_total"})
        )
        self.comparable_daily_mean: Dict[tuple, float] = (
            daily.groupby(["season", "workingday"])["daily_total"].mean().to_dict()
        )
        self.global_daily_mean: float = float(daily["daily_total"].mean())

        self.comparable_hourly_mean: Dict[tuple, float] = (
            train_val_df.groupby(["season", "workingday", "hr"])["cnt"].mean().to_dict()
        )
        self.global_hourly_mean: Dict[int, float] = (
            train_val_df.groupby("hr")["cnt"].mean().to_dict()
        )

    def _get_comparable_daily(self, day_df: pd.DataFrame) -> float:
        key = (int(day_df["season"].iloc[0]), int(day_df["workingday"].iloc[0]))
        return float(self.comparable_daily_mean.get(key, self.global_daily_mean))

    def _get_comparable_hourly(self, day_df: pd.DataFrame, hr: int) -> float:
        key = (int(day_df["season"].iloc[0]), int(day_df["workingday"].iloc[0]), int(hr))
        return float(self.comparable_hourly_mean.get(key, self.global_hourly_mean.get(hr, 0.0)))

    def compute_group_shap_matrix(self, day_df: pd.DataFrame) -> pd.DataFrame:
        """Compute 24 x G matrix of TreeSHAP contributions aggregated by semantic group."""
        X = day_df[self.feature_cols]
        shap_vals = np.asarray(self.explainer.shap_values(X))

        group_data: Dict[str, np.ndarray] = {}
        for g_name, cols in FEATURE_GROUPS.items():
            idxs = [self.feature_cols.index(c) for c in cols if c in self.feature_cols]
            if idxs:
                group_data[g_name] = shap_vals[:, idxs].sum(axis=1)
            else:
                group_data[g_name] = np.zeros(len(day_df), dtype=float)
        return pd.DataFrame(group_data)

    def explain_ml_day(self, day_df: pd.DataFrame, preds: np.ndarray) -> DayExplanation:
        """Generate model-faithful TreeSHAP explanation for the selected LightGBM forecast."""
        group_df = self.compute_group_shap_matrix(day_df)
        day_group_totals = {k: float(group_df[k].sum()) for k in group_df.columns}

        pred_total = float(preds.sum())
        typical_total = self._get_comparable_daily(day_df)
        diff_total = pred_total - typical_total

        day_type_str = (
            "a typical holiday"
            if int(day_df["holiday"].iloc[0]) == 1
            else ("a typical workday" if int(day_df["workingday"].iloc[0]) == 1 else "a typical weekend day")
        )

        # Rank drivers by absolute day-level SHAP impact (excluding time_of_day which sums near 0 across 24h)
        ranked_drivers = sorted(
            [(k, v) for k, v in day_group_totals.items() if k != "time_of_day"],
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )
        top_phrases = []
        phys = get_physical_weather_metrics(day_df)
        for g_key, g_val in ranked_drivers[:3]:
            if abs(g_val) < 15:
                continue
            direction = "pushing demand up" if g_val > 0 else "pulling demand down"
            label = GROUP_LABELS[g_key]
            if g_key == "expected_weather":
                label = (
                    f"{label} (~{phys['temp_c']}°C, {phys['hum_pct']}% humidity, "
                    f"{phys['wind_kmh']} km/h wind)"
                )
            top_phrases.append(
                f"{label} ({direction} by {int(round(abs(g_val))):,} rentals)"
            )

        direction_word = "higher" if diff_total >= 0 else "lower"
        drivers_text = "; ".join(top_phrases) if top_phrases else "balanced seasonal and daily patterns"
        day_summary = (
            f"The machine-learning forecast expects {int(round(pred_total)):,} total rentals, "
            f"which is {abs(int(round(diff_total))):,} {direction_word} than {day_type_str} in this season "
            f"({int(round(typical_total)):,} rentals). Key model drivers: {drivers_text}."
        )

        # Top 3 peak hours
        top3_idx = np.argsort(preds)[-3:][::-1]
        peak_explanations: List[PeakExplanation] = []
        for idx in top3_idx:
            hr = int(day_df["hr"].iloc[idx])
            hr_pred = float(preds[idx])
            hr_typical = self._get_comparable_hourly(day_df, hr)
            hr_diff = hr_pred - hr_typical

            row_shap = group_df.iloc[idx].to_dict()
            top_hr_drivers = sorted(row_shap.items(), key=lambda kv: abs(kv[1]), reverse=True)[:2]
            hr_reasons = []
            hr_temp_c = round(float(day_df["temp_lag24"].iloc[idx] * 41.0), 1)
            hr_hum_pct = int(round(float(day_df["hum_lag24"].iloc[idx] * 100.0)))
            for g_key, g_val in top_hr_drivers:
                label = GROUP_LABELS[g_key]
                if g_key == "expected_weather":
                    label = f"{label} (~{hr_temp_c}°C, {hr_hum_pct}% humidity)"
                hr_reasons.append(
                    f"{label} ({_signed_rentals(g_val)})"
                )

            comp_word = "above" if hr_diff >= 0 else "below"
            hr_summary = (
                f"Expected demand is {int(round(hr_pred)):,} rentals "
                f"({abs(int(round(hr_diff))):,} {comp_word} {day_type_str} at {_fmt_hour(hr)}). "
                f"Main contributors in the model: {' and '.join(hr_reasons)}."
            )
            peak_explanations.append(
                PeakExplanation(
                    hour=hr,
                    hour_label=_fmt_hour(hr),
                    predicted_rentals=round(hr_pred, 1),
                    typical_hour_rentals=round(hr_typical, 1),
                    summary=hr_summary,
                )
            )

        return DayExplanation(
            model_name=self.ml_model.name,
            predicted_total=round(pred_total, 1),
            typical_comparable_total=round(typical_total, 1),
            day_summary=day_summary,
            group_contributions=day_group_totals,
            peak_explanations=peak_explanations,
        )

    def explain_baseline_day(self, day_df: pd.DataFrame, preds: np.ndarray) -> DayExplanation:
        """Generate model-faithful explanation for the Same-Hour-Last-Week baseline."""
        pred_total = float(preds.sum())
        typical_total = self._get_comparable_daily(day_df)
        diff_total = pred_total - typical_total

        day_type_str = (
            "a typical holiday"
            if int(day_df["holiday"].iloc[0]) == 1
            else ("a typical workday" if int(day_df["workingday"].iloc[0]) == 1 else "a typical weekend day")
        )
        direction_word = "higher" if diff_total >= 0 else "lower"
        day_summary = (
            f"The baseline model copies observed rentals from the exact same hours 7 days ago, "
            f"predicting {int(round(pred_total)):,} total rentals. This is {abs(int(round(diff_total))):,} "
            f"{direction_word} than {day_type_str} in this season ({int(round(typical_total)):,} rentals), "
            f"because it directly reflects last week's ridership without adjusting for recent weather or holiday shifts."
        )

        top3_idx = np.argsort(preds)[-3:][::-1]
        peak_explanations: List[PeakExplanation] = []
        for idx in top3_idx:
            hr = int(day_df["hr"].iloc[idx])
            hr_pred = float(preds[idx])
            hr_typical = self._get_comparable_hourly(day_df, hr)
            hr_diff = hr_pred - hr_typical
            comp_word = "above" if hr_diff >= 0 else "below"
            hr_summary = (
                f"Predicted {int(round(hr_pred)):,} rentals solely because {int(round(hr_pred)):,} bikes "
                f"were rented at {_fmt_hour(hr)} seven days ago ({abs(int(round(hr_diff))):,} {comp_word} "
                f"{day_type_str} at this hour)."
            )
            peak_explanations.append(
                PeakExplanation(
                    hour=hr,
                    hour_label=_fmt_hour(hr),
                    predicted_rentals=round(hr_pred, 1),
                    typical_hour_rentals=round(hr_typical, 1),
                    summary=hr_summary,
                )
            )

        return DayExplanation(
            model_name="Baseline (Same-Hour Last Week)",
            predicted_total=round(pred_total, 1),
            typical_comparable_total=round(typical_total, 1),
            day_summary=day_summary,
            group_contributions={"recent_demand": diff_total},
            peak_explanations=peak_explanations,
        )
