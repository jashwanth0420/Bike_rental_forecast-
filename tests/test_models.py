"""Tests for backtest artifacts, output contracts, SLA runtime, and benchmark quality."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def test_backtest_artifacts_exist_and_complete():
    art = Path("artifacts")
    assert (art / "predictions.csv").exists()
    assert (art / "model_comparison.csv").exists()
    assert (art / "tuning_results.csv").exists()
    assert (art / "segment_comparison.csv").exists()
    assert (art / "ml_model.joblib").exists()
    assert (art / "metadata.json").exists()

    preds = pd.read_csv(art / "predictions.csv")
    assert len(preds) == 672
    for col in ("actual" if "actual" in preds.columns else "cnt", "pred_baseline", "pred_ts", "pred_ml"):
        assert col in preds.columns
        vals = preds[col].to_numpy(dtype=float)
        assert np.isfinite(vals).all()
        assert (vals >= 0).all()


def test_runtime_under_10_minutes_and_ml_beats_baseline():
    with open("artifacts/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["total_cpu_runtime_sec"] < 600.0

    comp = pd.read_csv("artifacts/model_comparison.csv")
    base_row = comp[comp["Model"].str.contains("Baseline")].iloc[0]
    ml_row = comp[comp["Selected"] == True].iloc[0]  # noqa: E712

    assert ml_row["Test MAE"] < base_row["Test MAE"]
    assert ml_row["Test RMSE"] < base_row["Test RMSE"]
