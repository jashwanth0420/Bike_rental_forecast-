"""Classical multi-seasonal time-series forecaster (MSTL + Exponential Smoothing)."""

from __future__ import annotations

import warnings
from typing import Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.tsa.seasonal import MSTL


class MSTLTimeSeriesForecaster:
    """Multi-seasonal time-series forecaster using MSTL (24h + 168h) and ETS trend.

    At each forecast origin (23:00 on Day D-1), decomposes the trailing history
    into daily (24h) and weekly (168h) seasonal components plus trend/remainder,
    forecasts the trend with Simple Exponential Smoothing, and projects the
    periodic daily and weekly components 24 hours ahead.
    """

    name = "MSTL + ETS (Time-Series)"

    def __init__(self, history_days: int = 28, periods: Tuple[int, int] = (24, 168)):
        self.history_days = history_days
        self.periods = periods

    def forecast_next_24h(self, history_cnt: pd.Series) -> np.ndarray:
        """Produce a 24-hour-ahead forecast from a univariate hourly rental series."""
        tail_len = self.history_days * 24
        y = history_cnt.iloc[-tail_len:].to_numpy(dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = MSTL(y, periods=self.periods, iterate=1).fit()

            # Trend + residual deseasonalized series
            seasonal_matrix = res.seasonal
            total_seasonal = seasonal_matrix.sum(axis=1)
            deseasonalized = y - total_seasonal

            ets = SimpleExpSmoothing(deseasonalized, initialization_method="estimated").fit(
                optimized=True
            )
            trend_forecast = ets.forecast(24)

            # Project each seasonal component cyclically 24 hours forward
            daily_comp = seasonal_matrix[-self.periods[0] :, 0]
            weekly_comp = seasonal_matrix[-self.periods[1] : -self.periods[1] + 24, 1]
            forecast = trend_forecast + daily_comp + weekly_comp

        return np.clip(forecast, 0.0, None)
