"""Rolling 24-hour-ahead backtesting engine, tuning pipeline, and artifact generator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.data_loader import load_raw_hourly, split_train_test
from src.leakage_guard import build_forecast_features
from src.models.baseline import SeasonalPersistenceBaseline
from src.models.ml_forecaster import LGBConfig, LightGBMForecaster, tune_lightgbm
from src.models.ts_forecaster import MSTLTimeSeriesForecaster
from src.validation import compute_28day_faithfulness_audit

ARTIFACTS_DIR = Path("artifacts")


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
    }


def run_rolling_backtest(
    csv_path: str | Path = "data/hour.csv",
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    test_days: int = 28,
) -> Dict[str, object]:
    """Execute full leakage-free tuning and rolling 24h-ahead test evaluation."""
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_hourly(csv_path)
    feat_df = build_forecast_features(raw_df)
    train_val_df, test_df = split_train_test(feat_df, test_days=test_days)

    # 1. Tune LightGBM strictly on pre-test validation folds
    t_tune0 = time.perf_counter()
    best_cfg, tuning_df = tune_lightgbm(train_val_df)
    time_tuning = time.perf_counter() - t_tune0
    tuning_df.to_csv(art_dir / "tuning_results.csv", index=False)

    test_dates = sorted(test_df["dteday"].unique())
    assert len(test_dates) == test_days

    # 2. Baseline rolling predictions (vectorized equivalent of day-by-day t-168h)
    t0 = time.perf_counter()
    baseline = SeasonalPersistenceBaseline().fit(train_val_df)
    pred_baseline = baseline.predict(test_df)
    time_baseline = time.perf_counter() - t0

    # 3. Rolling 24h-ahead MSTL + ETS time-series predictions
    t0 = time.perf_counter()
    ts_model = MSTLTimeSeriesForecaster(history_days=28, periods=(24, 168))
    ts_preds_list: List[np.ndarray] = []
    for day in test_dates:
        day_start_ts = pd.Timestamp(day)
        hist = feat_df.loc[feat_df["timestamp"] < day_start_ts, "cnt"]
        ts_preds_list.append(ts_model.forecast_next_24h(hist))
    pred_ts = np.concatenate(ts_preds_list)
    time_ts = time.perf_counter() - t0

    # 4. Rolling 24h-ahead Tuned LightGBM predictions (retrained at each day origin)
    t0 = time.perf_counter()
    ml_preds_list: List[np.ndarray] = []
    for day in test_dates:
        day_start_ts = pd.Timestamp(day)
        hist_df = feat_df[feat_df["timestamp"] < day_start_ts]
        day_df = feat_df[feat_df["dteday"] == day]
        ml_model = LightGBMForecaster(best_cfg).fit(hist_df)
        ml_preds_list.append(ml_model.predict(day_df))
    pred_ml = np.concatenate(ml_preds_list)
    time_ml = time.perf_counter() - t0

    # Save a reference LightGBM model fitted on train_val for fast interactive inspection
    # (and also save per-day predictions from the true rolling loop)
    ref_ml_model = LightGBMForecaster(best_cfg).fit(train_val_df)
    joblib.dump(ref_ml_model, art_dir / "ml_model.joblib")

    y_true = test_df["cnt"].to_numpy(dtype=float)

    # 5. Model comparison summary
    base_metrics = _compute_metrics(y_true, pred_baseline)
    ts_metrics = _compute_metrics(y_true, pred_ts)
    ml_metrics = _compute_metrics(y_true, pred_ml)

    def _imp(mae_val: float) -> float:
        return round(100.0 * (base_metrics["mae"] - mae_val) / base_metrics["mae"], 1)

    comparison_df = pd.DataFrame(
        [
            {
                "Model": SeasonalPersistenceBaseline.name,
                "Test MAE": base_metrics["mae"],
                "Test RMSE": base_metrics["rmse"],
                "MAE Improvement vs Baseline (%)": 0.0,
                "CPU Runtime (s)": round(time_baseline, 2),
                "Complexity": "Low (seasonal lag lookup)",
                "Selected": False,
            },
            {
                "Model": MSTLTimeSeriesForecaster.name,
                "Test MAE": ts_metrics["mae"],
                "Test RMSE": ts_metrics["rmse"],
                "MAE Improvement vs Baseline (%)": _imp(ts_metrics["mae"]),
                "CPU Runtime (s)": round(time_ts, 2),
                "Complexity": "Medium (multi-seasonal decomposition + ETS)",
                "Selected": False,
            },
            {
                "Model": LightGBMForecaster.name,
                "Test MAE": ml_metrics["mae"],
                "Test RMSE": ml_metrics["rmse"],
                "MAE Improvement vs Baseline (%)": _imp(ml_metrics["mae"]),
                "CPU Runtime (s)": round(time_ml, 2),
                "Complexity": "Medium (gradient-boosted trees + TreeSHAP)",
                "Selected": True,
            },
        ]
    )
    comparison_df.to_csv(art_dir / "model_comparison.csv", index=False)

    # 6. Segmented error breakdown (Workday vs Weekend vs Holiday/Bad Weather)
    seg_rows: List[Dict[str, object]] = []
    is_unusual = (test_df["holiday"] == 1) | (test_df["weathersit_lag24"] >= 3)
    segments = {
        "Regular Workdays": (test_df["workingday"] == 1) & (~is_unusual),
        "Weekends": (test_df["workingday"] == 0) & (test_df["holiday"] == 0) & (~is_unusual),
        "Holidays / Prior Bad Weather": is_unusual,
    }
    for seg_name, mask in segments.items():
        if mask.sum() == 0:
            continue
        m_arr = mask.to_numpy()
        seg_rows.append(
            {
                "Segment": seg_name,
                "Hours": int(m_arr.sum()),
                "Baseline MAE": _compute_metrics(y_true[m_arr], pred_baseline[m_arr])["mae"],
                "Time-Series MAE": _compute_metrics(y_true[m_arr], pred_ts[m_arr])["mae"],
                "LightGBM MAE": _compute_metrics(y_true[m_arr], pred_ml[m_arr])["mae"],
            }
        )
    pd.DataFrame(seg_rows).to_csv(art_dir / "segment_comparison.csv", index=False)

    # 7. Persist 672-hour predictions & features for the UI
    preds_df = test_df.copy()
    preds_df["pred_baseline"] = pred_baseline
    preds_df["pred_ts"] = pred_ts
    preds_df["pred_ml"] = pred_ml
    preds_df.to_csv(art_dir / "predictions.csv", index=False)

    # Persist 28-day quantitative faithfulness audit
    audit_df = compute_28day_faithfulness_audit(ref_ml_model, test_df, train_val_df)
    audit_df.to_csv(art_dir / "faithfulness_audit.csv", index=False)

    # Persist metadata
    meta = {
        "best_config": vars(best_cfg),
        "tuning_cpu_sec": round(time_tuning, 2),
        "rolling_backtest_cpu_sec": round(time_baseline + time_ts + time_ml, 2),
        "total_cpu_runtime_sec": round(time_tuning + time_baseline + time_ts + time_ml, 2),
        "test_start": str(test_dates[0]),
        "test_end": str(test_dates[-1]),
        "test_hours": int(len(test_df)),
    }
    with open(art_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {
        "comparison": comparison_df,
        "tuning": tuning_df,
        "metadata": meta,
    }


if __name__ == "__main__":
    summary = run_rolling_backtest()
    print("=== MODEL COMPARISON ===")
    print(summary["comparison"].to_string(index=False))
    print("\n=== TUNING RESULTS ===")
    print(summary["tuning"][["experiment", "train_mae", "val_mae", "overfit_gap", "val_rmse", "cv_time_sec"]].to_string(index=False))
    print("\n=== METADATA ===")
    print(summary["metadata"])
