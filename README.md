# Bike_rental_forecast-

**Bike-Share Demand Planner with Explainable Forecasts** — an operational 24-hour-ahead bike-sharing demand forecasting and decision-support application built on the UCI Bike Sharing Dataset (2011–2012).

## Key Capabilities
- **Leakage-Free 24-Hour Rolling Forecasts:** All predictions for Day *D* are generated strictly at the `23:00 (Day D-1)` forecast origin using known calendar attributes, historical demand ($\le D-1$), and prior-day weather observations ($\le D-1$).
- **3-Model Benchmark & Anti-Overfit Tuning:** Compares *Same-Hour Last Week Baseline*, *MSTL + ETS*, and *Regularized LightGBM* across the 28-day (672-hour) held-out test set in under 1 minute on CPU.
- **Model-Faithful Explainability:** Contrastive TreeSHAP decomposition translated into plain English with physical units (`°C`, `% humidity`, `km/h wind`), dynamic model switching, and data-driven uncertainty communication.
- **Smart Rearrangement Window:** Finds the optimal continuous low-demand block $W^* = \arg\min_W \sum_{t \in W} \hat{D}_t$ with a 24-hour visual timeline.
- **Live Explanation Validation:** Interactive What-If sliders + 28-day quantitative faithfulness audit (`r = 0.979`).

## Project Structure
- `data/` — UCI Bike Sharing dataset (`hour.csv`, `day.csv`)
- `src/` — Data loader, leakage guard, models (`baseline.py`, `ml_forecaster.py`, `ts_forecaster.py`), backtest, explainability, uncertainty, operations, and validation
- `artifacts/` — Saved models, tuning logs, 672-hour predictions, and faithfulness audit
- `app.py` — Streamlit web application
- `tests/` — Automated tests for schema, leakage prevention, runtime, explainability, and validation
- `WRITEUP.md` — One-page technical write-up of explanation methodology, limitations, and validation

## Procedures to Run the Application

1. **Clone the repository and enter the folder:**
   ```bash
   git clone https://github.com/jashwanth0420/Bike_rental_forecast-.git
   cd Bike_rental_forecast-
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Re-run tuning, 28-day rolling backtest, and faithfulness audit:**
   *(Precomputed `artifacts/` are included; run this to reproduce from scratch in ~46s on CPU.)*
   ```bash
   python -m src.backtest
   ```

4. **Run automated tests:**
   ```bash
   pytest tests/test_data.py tests/test_leakage.py tests/test_models.py tests/test_explainability_and_validation.py -v
   ```

5. **Start the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```
   Open **http://localhost:8501** in your browser.
