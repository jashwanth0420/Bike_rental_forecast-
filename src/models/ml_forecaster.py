"""Feature-based LightGBM forecaster and leakage-free, anti-overfitting tuning."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.leakage_guard import get_feature_columns


@dataclass
class LGBConfig:
    feature_set: str = "extended"
    num_leaves: int = 31
    max_depth: int = 7
    learning_rate: float = 0.04
    n_estimators: int = 400
    training_window_days: int | None = None
    subsample: float = 0.80
    colsample_bytree: float = 0.75
    min_child_samples: int = 40
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0


class LightGBMForecaster:
    """Gradient-boosted tree forecaster operating strictly on forecast-origin features."""

    name = "LightGBM (Feature ML)"

    def __init__(self, config: LGBConfig | None = None):
        self.config = config or LGBConfig()
        self.feature_cols: List[str] = get_feature_columns(self.config.feature_set)
        self.model = lgb.LGBMRegressor(
            objective="regression",
            num_leaves=self.config.num_leaves,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            n_estimators=self.config.n_estimators,
            subsample=self.config.subsample,
            subsample_freq=1,
            colsample_bytree=self.config.colsample_bytree,
            min_child_samples=self.config.min_child_samples,
            reg_alpha=self.config.reg_alpha,
            reg_lambda=self.config.reg_lambda,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(self, train_df: pd.DataFrame) -> "LightGBMForecaster":
        df = train_df.dropna(subset=self.feature_cols + ["cnt"]).copy()
        if self.config.training_window_days is not None:
            cutoff = df["timestamp"].max() - pd.Timedelta(days=self.config.training_window_days)
            df = df[df["timestamp"] > cutoff]

        X = df[self.feature_cols]
        y = df["cnt"].to_numpy(dtype=float)
        self.model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols]
        preds = self.model.predict(X)
        return np.clip(preds, 0.0, None)


def tune_lightgbm(
    train_val_df: pd.DataFrame,
    val_folds: int = 3,
    fold_days: int = 14,
) -> Tuple[LGBConfig, pd.DataFrame]:
    """Tune LightGBM hyperparameters using rolling-origin CV on pre-test data.

    Tracks both Train MAE and Validation MAE (and their gap) to prevent overfitting
    while optimizing out-of-sample accuracy across feature sets, tree complexity,
    regularization, learning rate, and training window.
    """
    candidates: List[Tuple[str, LGBConfig]] = [
        (
            "1. Compact features + default reg",
            LGBConfig(feature_set="compact", num_leaves=31, max_depth=7, learning_rate=0.05, n_estimators=350, min_child_samples=30, reg_alpha=0.5, reg_lambda=2.0),
        ),
        (
            "2. Medium features + 7d stats",
            LGBConfig(feature_set="medium", num_leaves=31, max_depth=7, learning_rate=0.05, n_estimators=350, min_child_samples=30, reg_alpha=0.5, reg_lambda=2.0),
        ),
        (
            "3. Extended features (unregularized)",
            LGBConfig(feature_set="extended", num_leaves=63, max_depth=-1, learning_rate=0.05, n_estimators=400, min_child_samples=20, reg_alpha=0.0, reg_lambda=0.0, subsample=0.85, colsample_bytree=0.85),
        ),
        (
            "4. Extended + balanced depth & L1/L2 reg",
            LGBConfig(feature_set="extended", num_leaves=31, max_depth=7, learning_rate=0.04, n_estimators=450, min_child_samples=40, reg_alpha=1.0, reg_lambda=5.0, subsample=0.80, colsample_bytree=0.75),
        ),
        (
            "5. Extended + strong anti-overfit reg",
            LGBConfig(feature_set="extended", num_leaves=24, max_depth=6, learning_rate=0.03, n_estimators=550, min_child_samples=60, reg_alpha=2.0, reg_lambda=10.0, subsample=0.75, colsample_bytree=0.70),
        ),
        (
            "6. Extended + moderate leaves (40, depth=8)",
            LGBConfig(feature_set="extended", num_leaves=40, max_depth=8, learning_rate=0.03, n_estimators=500, min_child_samples=45, reg_alpha=1.5, reg_lambda=8.0, subsample=0.80, colsample_bytree=0.75),
        ),
        (
            "7. Extended + shallow trees (leaves=15, depth=5)",
            LGBConfig(feature_set="extended", num_leaves=15, max_depth=5, learning_rate=0.05, n_estimators=400, min_child_samples=40, reg_alpha=1.0, reg_lambda=5.0),
        ),
        (
            "8. Extended + recent 365-day window (reg)",
            LGBConfig(feature_set="extended", num_leaves=31, max_depth=7, learning_rate=0.04, n_estimators=450, training_window_days=365, min_child_samples=40, reg_alpha=1.0, reg_lambda=5.0),
        ),
    ]

    total_val_hours = val_folds * fold_days * 24
    val_start_idx = len(train_val_df) - total_val_hours
    fold_hours = fold_days * 24

    records: List[Dict[str, Any]] = []
    best_cfg = candidates[0][1]
    best_score = float("inf")

    for label, cfg in candidates:
        t0 = time.perf_counter()
        fold_train_maes: List[float] = []
        fold_val_maes: List[float] = []
        fold_val_rmses: List[float] = []

        for f in range(val_folds):
            f_start = val_start_idx + f * fold_hours
            f_end = f_start + fold_hours
            tr = train_val_df.iloc[:f_start]
            va = train_val_df.iloc[f_start:f_end]

            forecaster = LightGBMForecaster(cfg).fit(tr)
            tr_clean = tr.dropna(subset=forecaster.feature_cols + ["cnt"])
            tr_preds = forecaster.predict(tr_clean)
            va_preds = forecaster.predict(va)

            fold_train_maes.append(mean_absolute_error(tr_clean["cnt"].to_numpy(dtype=float), tr_preds))
            fold_val_maes.append(mean_absolute_error(va["cnt"].to_numpy(dtype=float), va_preds))
            fold_val_rmses.append(root_mean_squared_error(va["cnt"].to_numpy(dtype=float), va_preds))

        elapsed = time.perf_counter() - t0
        mean_train_mae = float(np.mean(fold_train_maes))
        mean_val_mae = float(np.mean(fold_val_maes))
        mean_val_rmse = float(np.mean(fold_val_rmses))
        overfit_gap = mean_val_mae - mean_train_mae

        row = {
            "experiment": label,
            "feature_set": cfg.feature_set,
            "num_leaves": cfg.num_leaves,
            "max_depth": cfg.max_depth,
            "min_child_samples": cfg.min_child_samples,
            "reg_alpha": cfg.reg_alpha,
            "reg_lambda": cfg.reg_lambda,
            "train_mae": round(mean_train_mae, 2),
            "val_mae": round(mean_val_mae, 2),
            "overfit_gap": round(overfit_gap, 2),
            "val_rmse": round(mean_val_rmse, 2),
            "cv_time_sec": round(elapsed, 2),
        }
        records.append(row)

        # Penalize excessive train-val overfit gap so we do not pick unregularized overfit trees
        selection_score = mean_val_mae + 0.10 * max(0.0, overfit_gap)
        if selection_score < best_score:
            best_score = selection_score
            best_cfg = cfg

    results_df = pd.DataFrame(records).sort_values("val_mae").reset_index(drop=True)
    return best_cfg, results_df
