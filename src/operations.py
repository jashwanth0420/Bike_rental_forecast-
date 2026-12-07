"""Data-driven operational decision support derived from the 24-hour forecast curve."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from src.explainability import _fmt_hour


@dataclass
class OperationalPlan:
    top_peaks_df: pd.DataFrame
    regime: str
    recommendation: str


def build_operational_plan(day_df: pd.DataFrame, preds: np.ndarray) -> OperationalPlan:
    """Derive peak-hour table and rebalancing windows directly from predicted hourly demand."""
    hours = day_df["hr"].to_numpy(dtype=int)
    diffs = np.diff(preds, prepend=preds[0])

    top3_idx = np.argsort(preds)[-3:][::-1]
    rows: List[dict] = []
    for rank, idx in enumerate(top3_idx, start=1):
        hr = int(hours[idx])
        rows.append(
            {
                "Rank": rank,
                "Peak Hour": _fmt_hour(hr),
                "Expected Rentals": int(round(preds[idx])),
                "Hourly Ramp (vs Prior Hr)": f"{int(round(diffs[idx])):+d}",
            }
        )
    top_peaks_df = pd.DataFrame(rows)

    # Identify steepest positive ramp-up hour (pre-peak rebalancing target)
    steepest_idx = int(np.argmax(diffs))
    steepest_hr = int(hours[steepest_idx])
    rebalance_start_hr = max(0, steepest_hr - 1)

    primary_peak_hr = int(hours[top3_idx[0]])
    peak_val = float(preds[top3_idx[0]])
    trough_val = float(np.min(preds))

    # Detect bimodal commute vs midday-focused pattern from predicted curve
    morning_max = float(np.max(preds[(hours >= 7) & (hours <= 9)]))
    midday_mean = float(np.mean(preds[(hours >= 11) & (hours <= 14)]))
    evening_max = float(np.max(preds[(hours >= 16) & (hours <= 19)]))

    if morning_max > midday_mean * 1.25 and evening_max > midday_mean * 1.25:
        regime = "Commute-Driven (Morning & Evening Peaks)"
        recommendation = (
            f"Prepare bike redistribution by {_fmt_hour(rebalance_start_hr)} ahead of the steepest "
            f"demand surge at {_fmt_hour(steepest_hr)} (+{int(round(diffs[steepest_idx])):,} rentals/hr). "
            f"Prioritize residential-to-downtown balancing before the morning peak and reverse staging "
            f"before the primary peak at {_fmt_hour(primary_peak_hr)} ({int(round(peak_val)):,} rentals)."
        )
    else:
        regime = "Midday / Leisure-Driven Curve"
        recommendation = (
            f"Demand builds gradually toward a primary peak at {_fmt_hour(primary_peak_hr)} "
            f"({int(round(peak_val)):,} rentals), with a peak-to-trough spread of "
            f"{int(round(peak_val - trough_val)):,} rentals/hr. Stage bikes near parks and high-traffic "
            f"hubs by {_fmt_hour(rebalance_start_hr)}."
        )

    return OperationalPlan(
        top_peaks_df=top_peaks_df,
        regime=regime,
        recommendation=recommendation,
    )


@dataclass
class RearrangementCandidate:
    start_hour: int
    end_hour: int
    window_label: str
    total_rentals: float
    avg_rentals: float
    objective_score: float
    demand_level: str
    disruption_risk: str


@dataclass
class SmartRearrangementPlan:
    duration_hours: int
    best_window: RearrangementCandidate
    alternatives: List[RearrangementCandidate]
    hourly_tiers: List[str]  # "low", "moderate", "high" for each 0..23
    hourly_scores_100: List[int]  # 0..100 normalized demand score for each 0..23


def _classify_demand_tier(val: float, day_max: float) -> str:
    if day_max <= 0:
        return "low"
    ratio = val / day_max
    if ratio < 0.25:
        return "low"
    if ratio < 0.55:
        return "moderate"
    return "high"


def compute_smart_rearrangement_window(
    preds: np.ndarray,
    duration_hours: int = 2,
    uncertainty_widths: np.ndarray | None = None,
) -> SmartRearrangementPlan:
    """Find the optimal continuous low-demand rearrangement window W* = argmin_W sum(D_hat_t) + penalties."""
    d = max(1, min(6, int(duration_hours)))
    y = np.asarray(preds, dtype=float)
    sigma = (
        np.asarray(uncertainty_widths, dtype=float)
        if uncertainty_widths is not None
        else np.zeros_like(y)
    )

    day_max = float(np.max(y)) if len(y) > 0 else 1.0
    day_mean = float(np.mean(y)) if len(y) > 0 else 1.0

    candidates: List[RearrangementCandidate] = []
    for start in range(0, 24 - d + 1):
        end = start + d  # exclusive end hour (e.g. 2..4 -> 02:00 - 04:00)
        window_y = y[start:end]
        window_s = sigma[start:end]

        total_y = float(np.sum(window_y))
        avg_y = float(np.mean(window_y))
        spike_penalty = 0.15 * float(np.max(window_y))
        uncertainty_penalty = 0.10 * float(np.sum(window_s))
        obj = total_y + spike_penalty + uncertainty_penalty

        ratio_to_mean = avg_y / max(day_mean, 1.0)
        if ratio_to_mean < 0.20:
            demand_level = "Very low"
            risk = "Low"
        elif ratio_to_mean < 0.45:
            demand_level = "Low"
            risk = "Low"
        elif ratio_to_mean < 0.80:
            demand_level = "Moderate"
            risk = "Moderate"
        else:
            demand_level = "High"
            risk = "High"

        end_label = "12:00 AM (next day)" if end == 24 else _fmt_hour(end)
        label = f"{_fmt_hour(start)} – {end_label}"

        candidates.append(
            RearrangementCandidate(
                start_hour=start,
                end_hour=end,
                window_label=label,
                total_rentals=round(total_y, 1),
                avg_rentals=round(avg_y, 1),
                objective_score=round(obj, 2),
                demand_level=demand_level,
                disruption_risk=risk,
            )
        )

    ranked = sorted(candidates, key=lambda c: c.objective_score)
    best = ranked[0]

    # Pick top 2 distinct alternatives (start hour at least 2 hours away from best when possible)
    alts: List[RearrangementCandidate] = []
    for cand in ranked[1:]:
        if all(abs(cand.start_hour - picked.start_hour) >= 2 for picked in [best] + alts):
            alts.append(cand)
        if len(alts) == 2:
            break
    if len(alts) < 2:
        for cand in ranked[1:]:
            if cand not in alts:
                alts.append(cand)
            if len(alts) == 2:
                break

    tiers = [_classify_demand_tier(float(v), day_max) for v in y]
    scores_100 = [int(round(100.0 * float(v) / max(day_max, 1.0))) for v in y]

    return SmartRearrangementPlan(
        duration_hours=d,
        best_window=best,
        alternatives=alts,
        hourly_tiers=tiers,
        hourly_scores_100=scores_100,
    )
