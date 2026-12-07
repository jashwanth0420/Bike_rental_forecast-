"""Tests for model-faithful explainability, jargon-free text, uncertainty, and perturbation checks."""

import re

import joblib
import numpy as np
import pandas as pd

from src.data_loader import load_raw_hourly, split_train_test
from src.explainability import ForecastExplainer
from src.leakage_guard import build_forecast_features, get_feature_columns
from src.uncertainty import UncertaintyAnalyzer
from src.validation import PERTURBATION_OPTIONS, run_perturbation_check

RAW_FEATURE_TOKENS = [
    "lag_24",
    "lag_48",
    "lag_168",
    "roll_7d",
    "roll_14d",
    "weathersit",
    "workingday",
    "windspeed",
    "atemp",
    "hr_sin",
    "hr_cos",
    "dow_sin",
    "dow_cos",
    "prev_day_",
    "temp_lag24",
    "hum_lag24",
]


def test_shap_additivity_and_no_raw_jargon():
    df = build_forecast_features(load_raw_hourly("data/hour.csv"))
    train_val, _ = split_train_test(df, test_days=28)
    preds_df = pd.read_csv("artifacts/predictions.csv")
    ml_model = joblib.load("artifacts/ml_model.joblib")

    explainer = ForecastExplainer(ml_model, train_val)
    sample_day = preds_df["dteday"].iloc[0]
    day_df = preds_df[preds_df["dteday"] == sample_day].reset_index(drop=True)

    # Check SHAP additivity on reference model predictions
    X = day_df[ml_model.feature_cols]
    shap_vals = np.asarray(explainer.explainer.shap_values(X))
    expected_val = float(np.asarray(explainer.explainer.expected_value).ravel()[0])
    raw_preds = ml_model.model.predict(X)
    np.testing.assert_allclose(expected_val + shap_vals.sum(axis=1), raw_preds, atol=1e-3)

    # Check ML vs Baseline explanation differences & zero raw feature jargon
    ml_exp = explainer.explain_ml_day(day_df, day_df["pred_ml"].to_numpy())
    base_exp = explainer.explain_baseline_day(day_df, day_df["pred_baseline"].to_numpy())

    assert ml_exp.day_summary != base_exp.day_summary
    assert len(ml_exp.peak_explanations) == 3
    assert len(base_exp.peak_explanations) == 3

    all_text = " ".join(
        [ml_exp.day_summary, base_exp.day_summary]
        + [p.summary for p in ml_exp.peak_explanations]
        + [p.summary for p in base_exp.peak_explanations]
    )
    for token in RAW_FEATURE_TOKENS:
        assert not re.search(rf"\b{re.escape(token)}\b", all_text), f"Found raw feature token '{token}'"


def test_uncertainty_flags_holiday_and_perturbation_is_faithful():
    df = build_forecast_features(load_raw_hourly("data/hour.csv"))
    train_val, _ = split_train_test(df, test_days=28)
    preds_df = pd.read_csv("artifacts/predictions.csv")
    ml_model = joblib.load("artifacts/ml_model.joblib")

    analyzer = UncertaintyAnalyzer().fit(train_val)
    holiday_days = preds_df.loc[preds_df["holiday"] == 1, "dteday"].unique()
    assert len(holiday_days) > 0
    rel = analyzer.assess_day(preds_df[preds_df["dteday"] == holiday_days[0]])
    assert rel.level in ("Moderate", "Reduced")
    assert any("holiday" in r.lower() for r in rel.reasons)

    normal_day = preds_df.loc[preds_df["holiday"] == 0, "dteday"].iloc[0]
    day_df = preds_df[preds_df["dteday"] == normal_day].reset_index(drop=True)
    for factor in PERTURBATION_OPTIONS:
        res = run_perturbation_check(ml_model, day_df, factor, train_val_df=train_val)
        assert res.faithful, f"Perturbation failed for {factor}: {res.summary}"
