# Technical Write-Up: Explainable Bike-Share Demand Forecasting

## 1. Forecast-Time Integrity & Model Selection
To simulate real operations, all 24 hourly predictions for target Day $D$ are generated at **23:00 on Day $D-1$**. Target-day observed weather (`temp`, `hum`, `windspeed`, `weathersit`) and future rental counts are strictly withheld; only Day $D$'s known calendar attributes, historical demand ($\le D-1$), and observed weather ($\le D-1$) are used.

Across the held-out 28-day (672-hour) test period:
- **Baseline (Same-Hour Last Week):** Test MAE `62.70`, RMSE `110.02`, CPU runtime `0.00s`
- **MSTL + ETS (Time-Series):** Test MAE `55.70`, RMSE `79.48`, CPU runtime `3.34s`
- **Tuned LightGBM (Feature ML):** Test MAE `41.15` (**34.4% improvement over baseline**), RMSE `66.83`, CPU runtime `21.80s`

Total end-to-end CPU execution time (pre-test CV tuning + all three rolling models) is `46.07s` (well under the 10-minute constraint). **LightGBM** is selected for its superior accuracy, fast CPU execution, and exact **TreeSHAP** support.

## 2. Explanation Methodology
Operator explanations are derived directly from the active model's behavior—never from hardcoded rules:
- **LightGBM (Selected Model):** Exact **TreeSHAP** values are computed for each of the 24 hours and summed into five human-readable semantic groups (*recent ridership momentum*, *time-of-day rhythm*, *day-type schedule*, *expected weather conditions*, and *seasonal baseline*). Raw feature names (`lag_168`, `hum`, `weathersit`, etc.) are never shown. Day-level and top-3 peak-hour summaries compare the forecast against the empirical historical average for comparable days (same season and workday/weekend status) and quantify each driver's contribution in rentals.
- **Baseline Model:** When the user switches to the baseline, explanations dynamically update to reflect its exact mechanism—copying observed rentals from 7 days prior—and compare those values against a typical comparable day.
- **Uncertainty Communication:** An unsupervised `IsolationForest` fitted on training features, combined with holiday flags, prior severe weather checks, and empirical 80% validation residual bands, flags *Moderate* or *Reduced* reliability on unusual days (such as holidays or rare weather regimes).

## 3. Explanation Validation & Limitations
- **Validation:** Across all 28 test days (672 hours), the quantitative faithfulness audit measures a max raw TreeSHAP additivity gap of `2.61e-12 bikes`, `85.7%` (24/28 days) recent-demand neutralization sign match, `71.4%` (20/28 days) weather neutralization sign match, and `r = 0.979` correlation between TreeSHAP attributions and actual counterfactual shifts. The *Explanation Validation* tab also runs live controlled perturbations on any selected date while holding all other inputs fixed.
- **Limitations:** (1) The UCI dataset provides city-wide aggregate rentals rather than station-level dock counts, so rebalancing advice indicates *when* to stage bikes rather than exact station-to-station routes; (2) using prior-day observed weather as a forecast-time proxy cannot anticipate sudden overnight weather fronts; (3) rare holidays (<3% of training days) remain inherently harder to predict accurately.
