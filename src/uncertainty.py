"""Data-driven uncertainty quantification and out-of-distribution reliability scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.leakage_guard import get_feature_columns


@dataclass
class DayReliability:
    level: str  # "High", "Moderate", or "Reduced"
    score: float  # 0..100 (higher = more typical / reliable)
    reasons: List[str]
    interval_half_width: np.ndarray  # length 24


class UncertaintyAnalyzer:
    """Assesses forecast reliability using unsupervised OOD detection and empirical residuals."""

    def __init__(self, feature_set: str = "extended"):
        self.feature_cols = get_feature_columns(feature_set)
        self.scaler = StandardScaler()
        self.iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
        self.hourly_residual_q80: Dict[int, float] = {}
        self.global_q80: float = 75.0

    def fit(self, train_val_df: pd.DataFrame, model_preds: np.ndarray | None = None) -> "UncertaintyAnalyzer":
        clean = train_val_df.dropna(subset=self.feature_cols).copy()
        X = clean[self.feature_cols].to_numpy(dtype=float)
        X_scaled = self.scaler.fit_transform(X)
        self.iso.fit(X_scaled)

        if model_preds is not None and len(model_preds) == len(train_val_df):
            abs_err = np.abs(train_val_df["cnt"].to_numpy(dtype=float) - model_preds)
            temp_df = pd.DataFrame({"hr": train_val_df["hr"].to_numpy(), "abs_err": abs_err})
            self.hourly_residual_q80 = (
                temp_df.groupby("hr")["abs_err"].quantile(0.80).to_dict()
            )
            self.global_q80 = float(np.quantile(abs_err, 0.80))
        else:
            self.hourly_residual_q80 = {h: 75.0 for h in range(24)}
            self.global_q80 = 75.0

        return self

    def assess_day(self, day_df: pd.DataFrame) -> DayReliability:
        """Evaluate whether a target day has unusual forecast-time patterns."""
        X = day_df[self.feature_cols].to_numpy(dtype=float)
        X_scaled = self.scaler.transform(X)
        iso_preds = self.iso.predict(X_scaled)  # -1 = anomaly, 1 = normal
        ood_fraction = float((iso_preds == -1).mean())

        reasons: List[str] = []
        penalty = 0.0

        if bool((day_df["holiday"] == 1).any()):
            reasons.append(
                "Public holiday: holidays make up less than 3% of historical data, "
                "so demand timing and volume are harder to predict."
            )
            penalty += 35.0

        bad_weather_hrs = int((day_df["weathersit_lag24"] >= 3).sum())
        if bad_weather_hrs > 0:
            reasons.append(
                f"Recent severe weather ({bad_weather_hrs} hours of rain/snow in the prior day's "
                "observations): riders are sensitive to sudden weather shifts."
            )
            penalty += 25.0

        # Check temperature extremity via z-score against training distribution
        temp_idx = self.feature_cols.index("temp_lag24")
        max_temp_z = float(np.max(np.abs(X_scaled[:, temp_idx])))
        if max_temp_z > 2.0:
            reasons.append(
                "Unusual recent temperature relative to the historical training average."
            )
            penalty += 15.0

        if ood_fraction >= 0.25:
            reasons.append(
                f"Unfamiliar input pattern: {int(round(ood_fraction * 100))}% of hours fall outside "
                "typical historical operating conditions."
            )
            penalty += 25.0

        score = max(10.0, min(100.0, 100.0 - penalty))
        if score < 60.0:
            level = "Reduced"
        elif score < 85.0:
            level = "Moderate"
        else:
            level = "High"

        if not reasons:
            reasons.append(
                "Typical operating conditions: calendar and recent demand/weather patterns closely "
                "match historical training data."
            )

        base_widths = np.array(
            [self.hourly_residual_q80.get(int(h), self.global_q80) for h in day_df["hr"]],
            dtype=float,
        )
        # Widen interval proportionally when reliability is reduced
        multiplier = 1.0 if level == "High" else (1.25 if level == "Moderate" else 1.55)
        return DayReliability(
            level=level,
            score=round(score, 1),
            reasons=reasons,
            interval_half_width=base_widths * multiplier,
        )
