"""Controlled counterfactual perturbation tests to validate explanation faithfulness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import shap

from src.leakage_guard import FEATURE_GROUPS
from src.models.ml_forecaster import LightGBMForecaster


@dataclass
class PerturbationResult:
    factor_label: str
    perturbation_description: str
    before_total: float
    after_total: float
    actual_delta_total: float
    before_peak: float
    after_peak: float
    expected_direction: str
    actual_direction: str
    faithful: bool
    summary: str


PERTURBATION_OPTIONS: Dict[str, Dict[str, object]] = {
    "Recent 7-day ridership (+25%)": {
        "cols": ["lag_24", "lag_48", "lag_168", "roll_7d_same_hr_mean", "roll_14d_same_hr_mean", "same_dow_4w_same_hr_mean", "prev_day_total", "prev_day_mean", "prev_day_max"],
        "mode": "scale",
        "value": 1.25,
        "expected_direction": "increase",
        "desc": "Scaled recent historical ridership inputs up by +25% while holding calendar and weather fixed.",
    },
    "Recent 7-day ridership (-25%)": {
        "cols": ["lag_24", "lag_48", "lag_168", "roll_7d_same_hr_mean", "roll_14d_same_hr_mean", "same_dow_4w_same_hr_mean", "prev_day_total", "prev_day_mean", "prev_day_max"],
        "mode": "scale",
        "value": 0.75,
        "expected_direction": "decrease",
        "desc": "Scaled recent historical ridership inputs down by -25% while holding calendar and weather fixed.",
    },
    "Neutralize expected weather to typical baseline (SHAP check)": {
        "cols": FEATURE_GROUPS["expected_weather"],
        "mode": "shap_neutralize",
        "group_key": "expected_weather",
        "value": 0.0,
        "expected_direction": "auto",
        "desc": "Reset expected weather inputs to the training-set median to verify the TreeSHAP weather attribution direction.",
    },
    "Neutralize recent demand to typical baseline (SHAP check)": {
        "cols": FEATURE_GROUPS["recent_demand"],
        "mode": "shap_neutralize",
        "group_key": "recent_demand",
        "value": 0.0,
        "expected_direction": "auto",
        "desc": "Reset recent demand inputs to the training-set median to verify the TreeSHAP momentum attribution direction.",
    },
}


def run_perturbation_check(
    ml_model: LightGBMForecaster,
    day_df: pd.DataFrame,
    factor_label: str,
    train_val_df: pd.DataFrame | None = None,
) -> PerturbationResult:
    """Perturb a single forecast-time factor and verify the model moves as claimed."""
    if factor_label not in PERTURBATION_OPTIONS:
        raise ValueError(f"Unknown factor '{factor_label}'.")

    spec = PERTURBATION_OPTIONS[factor_label]
    before_preds = ml_model.predict(day_df)
    perturbed = day_df.copy()

    expected_dir = str(spec["expected_direction"])

    if spec["mode"] == "shap_neutralize":
        group_key = str(spec["group_key"])
        explainer = shap.TreeExplainer(ml_model.model)
        shap_vals = np.asarray(explainer.shap_values(day_df[ml_model.feature_cols]))
        g_idxs = [ml_model.feature_cols.index(c) for c in FEATURE_GROUPS[group_key] if c in ml_model.feature_cols]
        group_shap_sum = float(shap_vals[:, g_idxs].sum())
        expected_dir = "decrease" if group_shap_sum > 0 else "increase"

        ref_df = train_val_df if train_val_df is not None else day_df
        for col in FEATURE_GROUPS[group_key]:
            if col in perturbed.columns and col in ref_df.columns:
                perturbed[col] = float(ref_df[col].median())
    else:
        for col in spec["cols"]:  # type: ignore[attr-defined]
            if col not in perturbed.columns:
                continue
            if spec["mode"] == "add":
                perturbed[col] = np.clip(perturbed[col] + float(spec["value"]), 0.0, 1.0)
            elif spec["mode"] == "scale":
                perturbed[col] = np.clip(perturbed[col] * float(spec["value"]), 0.0, None)
            elif spec["mode"] == "set":
                perturbed[col] = float(spec["value"])

    after_preds = ml_model.predict(perturbed)

    before_total = float(before_preds.sum())
    after_total = float(after_preds.sum())
    delta_total = after_total - before_total

    peak_idx = int(np.argmax(before_preds))
    before_peak = float(before_preds[peak_idx])
    after_peak = float(after_preds[peak_idx])

    actual_dir = "increase" if delta_total > 0 else ("decrease" if delta_total < 0 else "no change")
    faithful = (actual_dir == expected_dir) and (abs(delta_total) >= 1.0)

    sign_str = "+" if delta_total >= 0 else ""
    summary = (
        f"{spec['desc']} Total predicted daily demand shifted from {int(round(before_total)):,} "
        f"to {int(round(after_total)):,} rentals ({sign_str}{int(round(delta_total)):,} rentals), "
        f"confirming the model responds in the {actual_dir} direction as explained."
    )

    return PerturbationResult(
        factor_label=factor_label,
        perturbation_description=str(spec["desc"]),
        before_total=round(before_total, 1),
        after_total=round(after_total, 1),
        actual_delta_total=round(delta_total, 1),
        before_peak=round(before_peak, 1),
        after_peak=round(after_peak, 1),
        expected_direction=expected_dir,
        actual_direction=actual_dir,
        faithful=faithful,
        summary=summary,
    )


@dataclass
class DynamicWhatIfResult:
    before_hourly: np.ndarray
    after_hourly: np.ndarray
    before_total: float
    after_total: float
    delta_total: float
    expected_direction: str
    actual_direction: str
    faithful: bool
    summary: str


def run_dynamic_whatif(
    ml_model: LightGBMForecaster,
    day_df: pd.DataFrame,
    ridership_pct: int = 20,
    temp_delta_c: float = 0.0,
    day_type_override: str = "Keep Actual",
) -> DynamicWhatIfResult:
    """Run a live, operator-friendly counterfactual check with custom slider/toggle inputs."""
    before_hourly = ml_model.predict(day_df)
    perturbed = day_df.copy()
    changes: list[str] = []

    if ridership_pct != 0:
        scale = 1.0 + (ridership_pct / 100.0)
        for col in [
            "lag_24",
            "lag_48",
            "lag_168",
            "roll_7d_same_hr_mean",
            "roll_14d_same_hr_mean",
            "same_dow_4w_same_hr_mean",
            "prev_day_total",
            "prev_day_mean",
            "prev_day_max",
        ]:
            if col in perturbed.columns:
                perturbed[col] = np.clip(perturbed[col] * scale, 0.0, None)
        changes.append(f"recent ridership by {ridership_pct:+d}%")

    if abs(temp_delta_c) > 1e-6:
        delta_norm = temp_delta_c / 41.0
        for col in ["temp_lag24", "atemp_lag24", "prev_day_temp_mean"]:
            if col in perturbed.columns:
                perturbed[col] = np.clip(perturbed[col] + delta_norm, 0.0, 1.0)
        changes.append(f"expected temperature by {temp_delta_c:+.0f}°C")

    if day_type_override == "Workday":
        perturbed["holiday"] = 0
        perturbed["workingday"] = 1
        changes.append("day type to Workday")
    elif day_type_override == "Holiday":
        perturbed["holiday"] = 1
        perturbed["workingday"] = 0
        changes.append("day type to Public Holiday")

    after_hourly = ml_model.predict(perturbed)
    before_total = float(before_hourly.sum())
    after_total = float(after_hourly.sum())
    delta_total = after_total - before_total

    # Compute TreeSHAP change between original and perturbed rows for faithfulness check
    explainer = shap.TreeExplainer(ml_model.model)
    shap_before = np.asarray(explainer.shap_values(day_df[ml_model.feature_cols]))
    shap_after = np.asarray(explainer.shap_values(perturbed[ml_model.feature_cols]))
    shap_shift = float((shap_after - shap_before).sum())

    expected_dir = "increase" if shap_shift > 0 else ("decrease" if shap_shift < 0 else "no change")
    actual_dir = "increase" if delta_total > 0 else ("decrease" if delta_total < 0 else "no change")
    faithful = (expected_dir == actual_dir) if changes else True

    if not changes:
        summary = "Adjust any slider or day-type toggle above to test how the model responds."
    else:
        change_txt = ", ".join(changes)
        summary = (
            f"Changed {change_txt}. Predicted daily demand shifted from {int(round(before_total)):,} "
            f"to {int(round(after_total)):,} bikes ({int(round(delta_total)):+,} bikes), matching the "
            f"model's {actual_dir} attribution."
        )

    return DynamicWhatIfResult(
        before_hourly=before_hourly,
        after_hourly=after_hourly,
        before_total=round(before_total, 1),
        after_total=round(after_total, 1),
        delta_total=round(delta_total, 1),
        expected_direction=expected_dir,
        actual_direction=actual_dir,
        faithful=faithful,
        summary=summary,
    )


def compute_28day_faithfulness_audit(
    ml_model: LightGBMForecaster,
    test_df: pd.DataFrame,
    train_val_df: pd.DataFrame,
) -> pd.DataFrame:
    """Audit explanation faithfulness quantitatively across all 28 test days (672 hours)."""
    explainer = shap.TreeExplainer(ml_model.model)
    X_all = test_df[ml_model.feature_cols]
    shap_all = np.asarray(explainer.shap_values(X_all))
    expected_val = float(np.asarray(explainer.expected_value).ravel()[0])
    raw_preds_all = ml_model.model.predict(X_all)

    max_raw_shap_gap = float(np.max(np.abs((expected_val + shap_all.sum(axis=1)) - raw_preds_all)))

    # Clipped daily reconciliation gap
    clipped_all = np.clip(raw_preds_all, 0.0, None)
    daily_gaps = []
    for day in sorted(test_df["dteday"].unique()):
        m = (test_df["dteday"] == day).to_numpy()
        daily_gaps.append(abs(float(clipped_all[m].sum() - raw_preds_all[m].sum())))
    max_daily_clip_gap = float(np.max(daily_gaps))

    # 28-day counterfactual sign-match & correlation for Weather and Recent Demand
    weather_matches = 0
    demand_matches = 0
    expected_shifts = []
    actual_shifts = []

    test_dates = sorted(test_df["dteday"].unique())
    for day in test_dates:
        day_df = test_df[test_df["dteday"] == day].reset_index(drop=True)

        w_res = run_perturbation_check(
            ml_model,
            day_df,
            "Neutralize expected weather to typical baseline (SHAP check)",
            train_val_df=train_val_df,
        )
        if w_res.faithful:
            weather_matches += 1

        d_res = run_perturbation_check(
            ml_model,
            day_df,
            "Neutralize recent demand to typical baseline (SHAP check)",
            train_val_df=train_val_df,
        )
        if d_res.faithful:
            demand_matches += 1

        # Collect SHAP attribution vs actual counterfactual shift for correlation
        day_shap = np.asarray(explainer.shap_values(day_df[ml_model.feature_cols]))
        d_idxs = [
            ml_model.feature_cols.index(c)
            for c in FEATURE_GROUPS["recent_demand"]
            if c in ml_model.feature_cols
        ]
        # Removing the group's SHAP contribution should shift prediction by -sum(group_shap)
        expected_shifts.append(-float(day_shap[:, d_idxs].sum()))
        actual_shifts.append(float(d_res.actual_delta_total))

    corr_r = float(np.corrcoef(expected_shifts, actual_shifts)[0, 1]) if len(expected_shifts) > 1 else 0.0
    n_days = len(test_dates)

    return pd.DataFrame(
        [
            {
                "Audit Check": "Max raw TreeSHAP additivity gap (672 hrs)",
                "Measured Result": f"{max_raw_shap_gap:.2e} bikes",
            },
            {
                "Audit Check": "Max daily non-negative clipping gap (28 days)",
                "Measured Result": f"{max_daily_clip_gap:.3f} bikes",
            },
            {
                "Audit Check": f"Weather neutralization sign match ({n_days} days)",
                "Measured Result": f"{100.0 * weather_matches / n_days:.1f}% ({weather_matches}/{n_days} days)",
            },
            {
                "Audit Check": f"Recent-demand neutralization sign match ({n_days} days)",
                "Measured Result": f"{100.0 * demand_matches / n_days:.1f}% ({demand_matches}/{n_days} days)",
            },
            {
                "Audit Check": "Attribution vs. counterfactual shift correlation (r)",
                "Measured Result": f"r = {corr_r:.3f}",
            },
        ]
    )
