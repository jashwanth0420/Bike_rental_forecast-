# Bike-Share Demand Planner: Technical Write-Up
**Live App:** `http://localhost:8501` &nbsp;|&nbsp; **Repository:** [Bike_rental_forecast-](https://github.com/jashwanth0420/Bike_rental_forecast-)

**Operational Pain Point:** City bike-share operations staff must schedule fleet rearrangements during low-demand hours and stage bikes before morning and evening commute peaks. Because dispatchers are not data scientists, they need 24-hour-ahead forecasts paired with plain-language explanations in physical units (`°C`, `% humidity`, `km/h wind`), honest uncertainty warnings, and verifiable model behavior—never raw feature names (`hum`, `lag_168`) or generic hardcoded text.

---

## 1. What the System Builds & Explanation Method
* **Leakage-Free Forecast Origin (`D-1 23:00`):** The pipeline reindexes UCI Bike Sharing (`hour.csv`, 2011–2012) onto a continuous hourly grid (zero-filling omitted zero-rental hours) and reserves the final **28 days (672 hours: Dec 4–31, 2012)** as a held-out test set. Every prediction for Day *D* uses only Day *D* calendar attributes, historical demand ($\le D-1$), and prior-day weather observations ($\le D-1$). Target-day observed weather and future rentals are strictly excluded and verified via automated poison tests (`tests/test_leakage.py`).
* **Model-Faithful Contrastive Explanations:** For the selected **LightGBM** model, exact `shap.TreeExplainer` values decompose each hourly prediction into five plain-language concepts (*recent ridership momentum*, *time-of-day rhythm*, *day-type schedule*, *expected weather conditions* in `°C / % / km/h`, and *seasonal baseline*). Day-level and top-3 peak-hour summaries contrast tomorrow's forecast against comparable historical days (same season and workday/weekend status). Switching the UI selector to **Same-Hour Last Week** dynamically rewrites all explanations to reflect exact 7-day-lag copying.
* **Pre-Cutoff Uncertainty & Smart Rearrangement Window:** An unsupervised `IsolationForest` fitted on training features, combined with holiday flags, prior severe weather checks, and empirical 80% validation residual bands, assigns **High**, **Moderate**, or **Reduced** reliability tiers. The **Smart Rearrangement Window** solves $W^* = \arg\min_W \left(\sum_{t \in W} \hat{D}_t + 0.15 \max_{t \in W} \hat{D}_t + 0.10 \sum_{t \in W} \sigma_t\right)$ across 1–3 hour blocks and highlights the optimal low-demand window on a 24-hour visual grid.

---

## 2. Validation & Benchmark Results

### Table 1. 28-Day Faithfulness Audit (672 Test Hours)
| Audit Check | Measured Result |
| :--- | :--- |
| Max raw TreeSHAP additivity gap (672 hrs) | **`2.61e-12` bikes** |
| Weather neutralization sign match (28 days) | **`71.4%` (`20/28` days)** |
| Recent-demand neutralization sign match (28 days) | **`85.7%` (`24/28` days)** |
| Attribution vs. counterfactual shift correlation | **`r = 0.979`** |
| Raw feature jargon leaks (`pytest` regex audit) | **`0` leaks** |
| Live What-If Simulator (Tab 3) | Real-time sliders (`%` ridership, `°C` temp, day type) verified vs. TreeSHAP |

### Table 2. 28-Day Rolling Benchmark & Anti-Overfit Selection (Dec 4–31, CPU)
| Model | Test MAE | Test RMSE | Improvement vs. Baseline | CPU Runtime |
| :--- | :---: | :---: | :---: | :---: |
| **Regularized LightGBM (Selected)** | **41.15** | **66.83** | **-34.4% MAE** | **21.80 s** |
| **MSTL + ETS (Time-Series)** | 55.70 | 79.48 | -11.2% MAE | 3.34 s |
| **Baseline (Same-Hour Last Week)** | 62.70 | 110.02 | — | 0.00 s |

* **Anti-Overfitting Tuning & Speed:** Eight pre-test rolling-origin CV experiments tracked `train_mae`, `val_mae`, and `overfit_gap`. Selecting via `val_mae + 0.10 * overfit_gap` chose regularized LightGBM (`num_leaves=40, max_depth=8, min_child_samples=45, reg_alpha=1.5, reg_lambda=8.0`), cutting `overfit_gap` from `40.09` to `30.61` and improving Test RMSE from `67.36` to `66.83`. Total end-to-end CPU runtime (CV tuning + all 3 rolling models) is **`46.07 s`** (under the 600s SLA).

---

## 3. Limitations & Leakage Guardrails
1. **City-Level Aggregation:** UCI data records system-wide rentals rather than station-level dock inventories; the Smart Rearrangement Window identifies *when* to move bikes, not exact station-to-station routes.
2. **Prior-Day Weather Proxy:** Using Day *D-1* weather observations guarantees zero target-day leakage, but cannot anticipate sudden overnight weather fronts on Day *D*.
3. **Sparse Holiday History:** Public holidays represent <3% of training data (e.g., Christmas Day appears once prior), making pre-cutoff *Reduced* reliability warnings essential for operational buffering.
