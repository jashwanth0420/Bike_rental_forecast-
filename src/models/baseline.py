"""Simple seasonal persistence baseline: same hour last week (t - 168h)."""

from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalPersistenceBaseline:
    """Predicts each hour using the observed rental count 168 hours (7 days) earlier."""

    name = "Baseline (Same-Hour Last Week)"

    def fit(self, train_df: pd.DataFrame) -> "SeasonalPersistenceBaseline":
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if "lag_168" not in df.columns:
            raise ValueError("Input DataFrame must contain 'lag_168' feature.")
        preds = df["lag_168"].fillna(0.0).to_numpy(dtype=float)
        return np.clip(preds, 0.0, None)
