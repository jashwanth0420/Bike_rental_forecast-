"""Exact local execution of BikeShare_All_Models_Shootout.ipynb with CPU timing and tuning comparison."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import MSTL

warnings.filterwarnings("ignore")
SEED = 42

FEATURES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "weekend",
    "holiday",
    "workingday",
    "lag1",
    "lag2",
    "lag3",
    "lag24",
    "lag48",
    "lag168",
    "mean24",
    "mean168",
]


def score(actual, pred):
    a = np.asarray(actual, float)
    p = np.asarray(pred, float)
    ok = np.isfinite(a) & np.isfinite(p)
    return {
        "MAE": round(float(mean_absolute_error(a[ok], p[ok])), 2),
        "RMSE": round(float(mean_squared_error(a[ok], p[ok]) ** 0.5), 2),
        "evaluated_hours": int(ok.sum()),
    }


def main():
    t_total0 = time.perf_counter()

    hour = pd.read_csv(Path("data/hour.csv"))
    day = pd.read_csv(Path("data/day.csv"))

    hour["ts"] = pd.to_datetime(hour.dteday) + pd.to_timedelta(hour.hr, unit="h")
    hour = hour.sort_values("ts").drop_duplicates("ts").set_index("ts")
    idx = pd.date_range(hour.index.min(), hour.index.max(), freq="h")

    df = hour.reindex(idx).copy()
    df.index.name = "timestamp"
    df["actual"] = df["cnt"].astype(float)
    df["observed"] = df["actual"].notna()

    day["date"] = pd.to_datetime(day.dteday).dt.normalize()
    daycal = day.set_index("date")[["holiday", "workingday"]]
    df["holiday"] = [daycal.loc[t.normalize(), "holiday"] for t in df.index]
    df["workingday"] = [daycal.loc[t.normalize(), "workingday"] for t in df.index]

    TEST_HOURS = 28 * 24
    test_start = idx[-TEST_HOURS]
    pre = df.loc[df.index < test_start].copy()
    test = df.loc[df.index >= test_start].copy()

    def make_row(history, ts):
        hist = history.loc[history.index < ts].ffill().astype(float)
        v = hist.to_numpy()
        return [
            np.sin(2 * np.pi * ts.hour / 24),
            np.cos(2 * np.pi * ts.hour / 24),
            np.sin(2 * np.pi * ts.dayofweek / 7),
            np.cos(2 * np.pi * ts.dayofweek / 7),
            np.sin(2 * np.pi * (ts.month - 1) / 12),
            np.cos(2 * np.pi * (ts.month - 1) / 12),
            int(ts.dayofweek >= 5),
            int(df.loc[ts, "holiday"]),
            int(df.loc[ts, "workingday"]),
            v[-1],
            v[-2],
            v[-3],
            v[-24],
            v[-48],
            v[-168],
            np.mean(v[-24:]),
            np.mean(v[-168:]),
        ]

    def make_train(frame):
        # Vectorized equivalent of make_row for fast CPU execution
        hist = frame["actual"].ffill().astype(float)
        f = pd.DataFrame(index=frame.index)
        f["hour_sin"] = np.sin(2 * np.pi * frame.index.hour / 24)
        f["hour_cos"] = np.cos(2 * np.pi * frame.index.hour / 24)
        f["dow_sin"] = np.sin(2 * np.pi * frame.index.dayofweek / 7)
        f["dow_cos"] = np.cos(2 * np.pi * frame.index.dayofweek / 7)
        f["month_sin"] = np.sin(2 * np.pi * (frame.index.month - 1) / 12)
        f["month_cos"] = np.cos(2 * np.pi * (frame.index.month - 1) / 12)
        f["weekend"] = (frame.index.dayofweek >= 5).astype(int)
        f["holiday"] = frame["holiday"].astype(int)
        f["workingday"] = frame["workingday"].astype(int)
        f["lag1"] = hist.shift(1)
        f["lag2"] = hist.shift(2)
        f["lag3"] = hist.shift(3)
        f["lag24"] = hist.shift(24)
        f["lag48"] = hist.shift(48)
        f["lag168"] = hist.shift(168)
        f["mean24"] = hist.shift(1).rolling(24).mean()
        f["mean168"] = hist.shift(1).rolling(168).mean()

        valid = frame["actual"].notna() & (np.arange(len(frame)) >= 168)
        return f.loc[valid, FEATURES].to_numpy(dtype=float), frame.loc[valid, "actual"].to_numpy(dtype=float)

    def rolling_ml(model, history_frame, eval_frame):
        out = []
        for ds in eval_frame.index[::24]:
            dayidx = pd.date_range(ds, periods=24, freq="h")
            past = pd.concat([history_frame.actual, eval_frame.loc[eval_frame.index < ds, "actual"]]).sort_index()
            working = past.copy()
            for ts in dayidx:
                pred = max(0.0, float(model.predict(np.asarray(make_row(working, ts)).reshape(1, -1))[0]))
                out.append(pred)
                working.loc[ts] = pred
        return np.asarray(out)

    def weekly_baseline(history_frame, eval_frame):
        out = []
        for ds in eval_frame.index[::24]:
            dayidx = pd.date_range(ds, periods=24, freq="h")
            past = pd.concat([history_frame.actual, eval_frame.loc[eval_frame.index < ds, "actual"]]).sort_index().ffill()
            for ts in dayidx:
                src = ts - pd.Timedelta(hours=168)
                avail = past.loc[past.index <= src].dropna()
                out.append(float(avail.iloc[-1]))
        return np.asarray(out)

    # 8 pre-test validation experiments
    configs = [
        {"n_estimators": 250, "learning_rate": 0.04, "num_leaves": 15, "max_depth": -1},
        {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 15, "max_depth": -1},
        {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "max_depth": -1},
        {"n_estimators": 500, "learning_rate": 0.025, "num_leaves": 31, "max_depth": -1},
        {"n_estimators": 250, "learning_rate": 0.04, "num_leaves": 31, "max_depth": 6},
        {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, "max_depth": 8},
        {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 63, "max_depth": -1},
        {"n_estimators": 500, "learning_rate": 0.025, "num_leaves": 63, "max_depth": -1},
    ]

    val_start = pre.index[-14 * 24]
    fit = pre.loc[pre.index < val_start]
    val = pre.loc[pre.index >= val_start]
    Xfit, yfit = make_train(fit)

    tuning = []
    for k, cfg in enumerate(configs, 1):
        t0 = time.perf_counter()
        mdl = LGBMRegressor(**cfg, objective="regression", verbosity=-1, n_jobs=2, random_state=SEED)
        mdl.fit(Xfit, yfit)
        vp = rolling_ml(mdl, fit, val)
        row = {"experiment": k, **cfg, **score(val.actual, vp), "cpu_seconds": round(time.perf_counter() - t0, 2)}
        tuning.append(row)

    tuning_df = pd.DataFrame(tuning).sort_values("MAE").reset_index(drop=True)
    best_cfg = configs[int(tuning_df.iloc[0].experiment) - 1]

    # Compare Default LightGBM vs Tuned LightGBM on 28-day test
    Xpre, ypre = make_train(pre)

    t0 = time.perf_counter()
    default_lgbm = LGBMRegressor(objective="regression", verbosity=-1, n_jobs=2, random_state=SEED)
    default_lgbm.fit(Xpre, ypre)
    default_pred = rolling_ml(default_lgbm, pre, test)
    default_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    lgbm = LGBMRegressor(**best_cfg, objective="regression", verbosity=-1, n_jobs=2, random_state=SEED)
    lgbm.fit(Xpre, ypre)
    lgbm_pred = rolling_ml(lgbm, pre, test)
    lgbm_s = time.perf_counter() - t0

    # Baseline
    t0 = time.perf_counter()
    base_pred = weekly_baseline(pre, test)
    baseline_s = time.perf_counter() - t0

    # MSTL + ETS (notebook uses window_days=180; iterate=1 keeps CPU runtime fast)
    t0 = time.perf_counter()
    mstl_preds = []
    for ds in test.index[::24]:
        past = pd.concat([pre.actual, test.loc[test.index < ds, "actual"]]).sort_index()
        series = past.ffill().dropna().astype(float).iloc[-180 * 24 :]
        decomp = MSTL(series, periods=[24, 168], iterate=1).fit()
        seasonal = decomp.seasonal.sum(axis=1)
        deseasonalized = series - seasonal
        ets = ExponentialSmoothing(
            deseasonalized, trend="add", seasonal=None, initialization_method="estimated"
        ).fit(optimized=True)
        trend_fc = np.asarray(ets.forecast(24), float)
        seasonal_profile = np.asarray(seasonal.iloc[-24:], float)
        mstl_preds.extend(np.maximum(0.0, trend_fc + seasonal_profile))
    mstl_pred = np.asarray(mstl_preds)
    mstl_s = time.perf_counter() - t0

    total_s = time.perf_counter() - t_total0

    print("=== 8 PRE-TEST VALIDATION EXPERIMENTS ===")
    print(tuning_df.to_string(index=False))
    print("\nSelected Config:", best_cfg)

    print("\n=== TUNING IMPROVEMENT CHECK (DEFAULT vs TUNED ON 28-DAY TEST) ===")
    print("Default LightGBM:", score(test.actual, default_pred), f"CPU: {default_s:.2f}s")
    print("Tuned LightGBM:  ", score(test.actual, lgbm_pred), f"CPU: {lgbm_s:.2f}s")

    comp = pd.DataFrame(
        [
            {"model": "LightGBM (Tuned)", **score(test.actual, lgbm_pred), "cpu_seconds": round(lgbm_s, 2)},
            {"model": "MSTL + ETS", **score(test.actual, mstl_pred), "cpu_seconds": round(mstl_s, 2)},
            {"model": "Same-hour-last-week baseline", **score(test.actual, base_pred), "cpu_seconds": round(baseline_s, 2)},
        ]
    ).sort_values("MAE").reset_index(drop=True)
    print("\n=== FINAL MODEL COMPARISON ===")
    print(comp.to_string(index=False))
    print(f"\nTotal End-to-End CPU Runtime: {total_s:.2f}s (SLA < 600s)")


if __name__ == "__main__":
    main()
