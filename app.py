"""Simplistic, operator-focused Streamlit application for Bike-Share Demand Planning."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_raw_hourly, split_train_test
from src.explainability import ForecastExplainer, _fmt_hour, get_physical_weather_metrics
from src.leakage_guard import build_forecast_features
from src.operations import build_operational_plan, compute_smart_rearrangement_window
from src.uncertainty import UncertaintyAnalyzer
from src.validation import run_dynamic_whatif

ARTIFACTS_DIR = Path("artifacts")

st.set_page_config(
    page_title="Bike-Share Demand Planner",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stMarkdown, .stText, .stSelectbox, .stRadio, .stSlider {
        font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif !important;
        font-size: 18px !important;
    }
    p, li, .stMarkdown p, .stMarkdown li, label p {
        font-size: 18px !important;
        line-height: 1.6 !important;
    }
    .stCaption, [data-testid="stCaptionContainer"] p {
        font-size: 15px !important;
    }
    h1 {
        font-size: 38px !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    h2, h3, .stSubheader {
        font-size: 25px !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 16px !important;
        font-weight: 500 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 34px !important;
        font-weight: 700 !important;
    }
    button[data-baseweb="tab"] p {
        font-size: 18px !important;
        font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_runtime_assets():
    """Load precomputed backtest artifacts, fitted model, and explainability/OOD engines."""
    preds_df = pd.read_csv(ARTIFACTS_DIR / "predictions.csv")
    comparison_df = pd.read_csv(ARTIFACTS_DIR / "model_comparison.csv")
    tuning_df = pd.read_csv(ARTIFACTS_DIR / "tuning_results.csv")
    segment_df = pd.read_csv(ARTIFACTS_DIR / "segment_comparison.csv")
    audit_df = pd.read_csv(ARTIFACTS_DIR / "faithfulness_audit.csv")
    with open(ARTIFACTS_DIR / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    ml_model = joblib.load(ARTIFACTS_DIR / "ml_model.joblib")

    full_df = build_forecast_features(load_raw_hourly("data/hour.csv"))
    train_val_df, _ = split_train_test(full_df, test_days=28)

    explainer = ForecastExplainer(ml_model, train_val_df)
    train_preds = ml_model.predict(train_val_df.dropna(subset=ml_model.feature_cols))
    # Align predictions for empirical residual quantiles
    valid_mask = train_val_df[ml_model.feature_cols].notna().all(axis=1)
    aligned_preds = np.full(len(train_val_df), np.nan)
    aligned_preds[valid_mask.to_numpy()] = train_preds
    valid_train = train_val_df[valid_mask].copy()
    uncertainty = UncertaintyAnalyzer().fit(valid_train, train_preds)

    return {
        "preds_df": preds_df,
        "comparison_df": comparison_df,
        "tuning_df": tuning_df,
        "segment_df": segment_df,
        "audit_df": audit_df,
        "metadata": metadata,
        "ml_model": ml_model,
        "train_val_df": train_val_df,
        "explainer": explainer,
        "uncertainty": uncertainty,
    }


def main():
    if not (ARTIFACTS_DIR / "predictions.csv").exists():
        st.error("Backtest artifacts not found. Run `python -m src.backtest` first.")
        st.stop()

    assets = load_runtime_assets()
    preds_df: pd.DataFrame = assets["preds_df"]
    comparison_df: pd.DataFrame = assets["comparison_df"]
    tuning_df: pd.DataFrame = assets["tuning_df"]
    segment_df: pd.DataFrame = assets["segment_df"]
    audit_df: pd.DataFrame = assets["audit_df"]
    metadata: dict = assets["metadata"]
    ml_model = assets["ml_model"]
    explainer: ForecastExplainer = assets["explainer"]
    uncertainty: UncertaintyAnalyzer = assets["uncertainty"]

    st.title("Bike-Share Demand Planner")
    st.caption("24-hour-ahead hourly demand forecasting with model-faithful explanations")

    # Top controls
    available_dates = sorted(preds_df["dteday"].unique())
    ctrl_col1, ctrl_col2 = st.columns([1, 1])
    with ctrl_col1:
        selected_date = st.selectbox(
            "Select Forecast Date (28-Day Test Period)",
            options=available_dates,
            index=0,
        )
    with ctrl_col2:
        selected_model_label = st.radio(
            "Forecasting Model",
            options=["LightGBM (Selected Best Model)", "Baseline (Same-Hour Last Week)"],
            horizontal=True,
        )

    is_ml = selected_model_label.startswith("LightGBM")
    pred_col = "pred_ml" if is_ml else "pred_baseline"
    comp_row_idx = 2 if is_ml else 0
    model_metrics = comparison_df.iloc[comp_row_idx]

    day_df = preds_df[preds_df["dteday"] == selected_date].sort_values("hr").reset_index(drop=True)
    y_pred = day_df[pred_col].to_numpy(dtype=float)
    y_actual = day_df["cnt"].to_numpy(dtype=float)
    hours = day_df["hr"].to_numpy(dtype=int)
    hour_labels = [_fmt_hour(int(h)) for h in hours]

    # Classic, clean top-left editorial date header (Google Docs style, no emojis or dark cards)
    parsed_date = pd.Timestamp(selected_date)
    day_name_full = parsed_date.strftime("%A, %B %d, %Y")
    day_type_badge = (
        "Public Holiday"
        if int(day_df["holiday"].iloc[0]) == 1
        else ("Regular Workday" if int(day_df["workingday"].iloc[0]) == 1 else "Weekend")
    )
    st.markdown(
        f"""
        <div style="border-bottom:1px solid rgba(128,128,128,0.25);padding:4px 0 12px 0;margin:4px 0 16px 0;">
          <div style="font-size:26px;font-weight:600;letter-spacing:-0.01em;line-height:1.25;">{day_name_full}</div>
          <div style="font-size:14px;opacity:0.72;margin-top:3px;">{day_type_badge} &nbsp;·&nbsp; {selected_model_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compute model-faithful explanation, reliability, and operational plan
    if is_ml:
        day_exp = explainer.explain_ml_day(day_df, y_pred)
    else:
        day_exp = explainer.explain_baseline_day(day_df, y_pred)

    reliability = uncertainty.assess_day(day_df)
    op_plan = build_operational_plan(day_df, y_pred)

    tab1, tab2, tab3 = st.tabs(
        ["Daily Forecast & Operations", "Model Comparison & Tuning", "Explanation Validation"]
    )

    with tab1:
        # KPIs
        pred_total = int(round(y_pred.sum()))
        actual_total = int(round(y_actual.sum()))
        diff_vs_typical = int(round(y_pred.sum() - day_exp.typical_comparable_total))

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Expected Daily Rentals",
            f"{pred_total:,}",
            delta=f"{diff_vs_typical:+,} vs typical day",
        )
        k2.metric("Actual Daily Rentals", f"{actual_total:,}")
        k3.metric("Test MAE (672 hrs)", f"{model_metrics['Test MAE']:.2f}")
        k4.metric("Test RMSE (672 hrs)", f"{model_metrics['Test RMSE']:.2f}")

        # Forecast-time weather context in physical units (°C, %, km/h)
        phys = get_physical_weather_metrics(day_df)
        st.caption(
            f"**Forecast-Time Weather Input (from prior-day observations):** "
            f"{phys['condition']} · Avg {phys['temp_c']}°C (range {phys['temp_min_c']}–{phys['temp_max_c']}°C) · "
            f"{phys['hum_pct']}% humidity · {phys['wind_kmh']} km/h wind"
        )

        # Reliability banner
        rel_msg = f"**Forecast Reliability: {reliability.level}** — " + " ".join(reliability.reasons)
        if reliability.level == "High":
            st.success(rel_msg)
        elif reliability.level == "Moderate":
            st.warning(rel_msg)
        else:
            st.error(rel_msg)

        # 24-hour chart: Predicted vs Actual
        fig = go.Figure()
        if is_ml:
            upper = y_pred + reliability.interval_half_width
            lower = np.clip(y_pred - reliability.interval_half_width, 0.0, None)
            fig.add_trace(
                go.Scatter(
                    x=hour_labels + hour_labels[::-1],
                    y=np.concatenate([upper, lower[::-1]]),
                    fill="toself",
                    fillcolor="rgba(31, 119, 180, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="80% Typical Error Band",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=hour_labels,
                y=y_pred,
                mode="lines+markers",
                name="Predicted Rentals",
                line=dict(color="#1f77b4", width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=hour_labels,
                y=y_actual,
                mode="lines+markers",
                name="Actual Rentals",
                line=dict(color="#444444", width=2, dash="dot"),
            )
        )

        # Highlight top 3 peak hours
        top3_idx = np.argsort(y_pred)[-3:]
        fig.add_trace(
            go.Scatter(
                x=[hour_labels[i] for i in top3_idx],
                y=[y_pred[i] for i in top3_idx],
                mode="markers",
                name="Top 3 Predicted Peaks",
                marker=dict(color="#d62728", size=11, symbol="diamond"),
            )
        )

        # Compute Smart Rearrangement Window for chart shading and interactive timeline
        rw_duration = int(st.session_state.get("rw_duration_sel", 2))
        rearr_plan = compute_smart_rearrangement_window(
            y_pred,
            duration_hours=rw_duration,
            uncertainty_widths=reliability.interval_half_width if is_ml else None,
        )
        best_w = rearr_plan.best_window

        # Shade recommended rearrangement window on the 24h Plotly chart
        w_start_lbl = hour_labels[best_w.start_hour]
        w_end_idx = min(23, best_w.end_hour - 1)
        w_end_lbl = hour_labels[w_end_idx]
        fig.add_vrect(
            x0=w_start_lbl,
            x1=w_end_lbl,
            fillcolor="rgba(29, 185, 84, 0.16)",
            line_width=1,
            line_color="#1db954",
            annotation_text="🚲 Rearrangement Window",
            annotation_position="top left",
        )

        fig.update_layout(
            title=f"Hourly Demand Forecast vs. Actual — {selected_date}",
            xaxis_title="Hour of Day",
            yaxis_title="Bike Rentals",
            height=380,
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, width="stretch")

        st.divider()
        st.subheader("🚲 Smart Rearrangement Window")
        rw_col1, rw_col2 = st.columns([1, 1])
        with rw_col1:
            st.selectbox(
                "Required Rearrangement Duration (hours)",
                options=[1, 2, 3],
                index=1,
                key="rw_duration_sel",
            )
        with rw_col2:
            inspect_hr = st.selectbox(
                "Inspect Hour on Timeline",
                options=list(range(24)),
                index=best_w.start_hour,
                format_func=lambda h: f"{h:02d}:00 ({_fmt_hour(h)})",
            )

        # Hero Card + Metrics for Smart Rearrangement Window
        card_left, card_right = st.columns([1.2, 1])
        with card_left:
            st.markdown(
                f"""
                <div style="background:#161b22;border:1.5px solid #1db954;border-radius:12px;padding:16px 20px;margin-bottom:12px;">
                  <div style="font-size:13px;color:#8b949e;margin-bottom:4px;">🚲 Recommended Operator Schedule (Calculated from Forecast)</div>
                  <div style="font-size:26px;font-weight:700;color:#ffffff;margin-bottom:10px;">{best_w.window_label}</div>
                  <div style="display:flex;gap:24px;flex-wrap:wrap;font-size:14px;color:#c9d1d9;">
                    <div><span style="color:#8b949e;">Expected demand:</span> <b style="color:#1db954;">{best_w.demand_level}</b> (~{int(round(best_w.total_rentals)):,} bikes total)</div>
                    <div><span style="color:#8b949e;">Duration:</span> <b>{rearr_plan.duration_hours} hour(s)</b></div>
                    <div><span style="color:#8b949e;">Disruption risk:</span> <b>{best_w.disruption_risk}</b></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with card_right:
            alt_df = pd.DataFrame(
                [
                    {
                        "Alternative Window": a.window_label,
                        "Expected Rentals": int(round(a.total_rentals)),
                        "Demand Level": a.demand_level,
                        "Disruption Risk": a.disruption_risk,
                    }
                    for a in rearr_plan.alternatives
                ]
            )
            st.caption("Next Two Alternative Windows")
            st.dataframe(alt_df, width="stretch", hide_index=True)

        # 24-Hour Visual Tile Grid (4x6) matching screenshot aesthetic
        tier_colors = {"low": "#1db954", "moderate": "#eab308", "high": "#e06c55"}
        tiles_html = [
            '<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin-top:6px;margin-bottom:10px;">'
        ]
        for h in range(24):
            tier = rearr_plan.hourly_tiers[h]
            score_100 = rearr_plan.hourly_scores_100[h]
            bar_h = max(4, int(round(0.42 * score_100)))
            color = tier_colors[tier]
            in_best = best_w.start_hour <= h < best_w.end_hour
            is_selected = h == inspect_hr

            border = "2px solid #1db954" if in_best else ("2px solid #58a6ff" if is_selected else "1px solid #30363d")
            bg = "#14241c" if in_best else "#1b1f24"
            badge = "🚲" if in_best else ("👁️" if is_selected else "")

            tiles_html.append(
                f'<div style="background:{bg};border:{border};border-radius:10px;padding:8px 8px 6px 8px;'
                f'display:flex;flex-direction:column;justify-content:flex-end;height:74px;position:relative;">'
                f'<div style="position:absolute;top:5px;right:7px;font-size:13px;">{badge}</div>'
                f'<div style="width:100%;height:{bar_h}px;background:{color};border-radius:4px;margin-bottom:5px;"></div>'
                f'<div style="text-align:center;font-size:12px;color:#e6edf3;font-weight:600;">{h:02d}:00</div>'
                f'</div>'
            )
        tiles_html.append("</div>")
        st.markdown("".join(tiles_html), unsafe_allow_html=True)

        in_win_str = (
            "🚲 **Inside Recommended Rearrangement Window**"
            if best_w.start_hour <= inspect_hr < best_w.end_hour
            else "Outside recommended rearrangement window"
        )
        st.markdown(
            f"🟢 Low demand &nbsp;&nbsp; 🟡 Moderate &nbsp;&nbsp; 🔴 High demand &nbsp;&nbsp; 🚲 Recommended window &nbsp;|&nbsp; "
            f"**Selected hour {inspect_hr:02d}:00:** {int(round(y_pred[inspect_hr])):,} predicted bikes "
            f"(demand score **{rearr_plan.hourly_scores_100[inspect_hr]}/100**) · {in_win_str}"
        )
        st.caption(
            "Note: Forecasts represent city-wide hourly demand; this identifies the optimal low-demand time block "
            "for general fleet rearrangement rather than station-specific routing."
        )

        # Two-column operational & explanation layout
        left_col, right_col = st.columns([1, 1.3])

        with left_col:
            st.subheader("Top 3 Peak Hours")
            st.dataframe(op_plan.top_peaks_df, width="stretch", hide_index=True)

            st.subheader("Operational Recommendation")
            st.info(f"**Demand Pattern:** {op_plan.regime}\n\n{op_plan.recommendation}")

        with right_col:
            st.subheader("Why the Model Predicts This Demand")
            st.markdown(f"**Day-Level Explanation:** {day_exp.day_summary}")

            st.markdown("**Peak-Hour Explanations:**")
            for idx, peak in enumerate(day_exp.peak_explanations, start=1):
                st.markdown(f"- **Peak #{idx} ({peak.hour_label}):** {peak.summary}")

    with tab2:
        st.subheader("28-Day Rolling Backtest Comparison (672 Hours)")
        st.dataframe(comparison_df, width="stretch", hide_index=True)

        # Visual Model Comparison Charts (Error & CPU Runtime)
        mc_col1, mc_col2 = st.columns(2)
        with mc_col1:
            err_fig = go.Figure()
            err_fig.add_trace(
                go.Bar(
                    x=comparison_df["Model"],
                    y=comparison_df["Test MAE"],
                    name="Test MAE",
                    marker_color="#1f77b4",
                    text=comparison_df["Test MAE"].round(2),
                    textposition="outside",
                )
            )
            err_fig.add_trace(
                go.Bar(
                    x=comparison_df["Model"],
                    y=comparison_df["Test RMSE"],
                    name="Test RMSE",
                    marker_color="#ff7f0e",
                    text=comparison_df["Test RMSE"].round(2),
                    textposition="outside",
                )
            )
            err_fig.update_layout(
                title="Test Error by Approach (Lower is Better)",
                barmode="group",
                yaxis_title="Hourly Rentals Error",
                height=340,
                margin=dict(l=20, r=20, t=45, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(err_fig, width="stretch")

        with mc_col2:
            rt_fig = go.Figure()
            rt_fig.add_trace(
                go.Bar(
                    x=comparison_df["Model"],
                    y=comparison_df["CPU Runtime (s)"],
                    name="CPU Runtime (s)",
                    marker_color="#1db954",
                    text=comparison_df["CPU Runtime (s)"].round(2),
                    textposition="outside",
                )
            )
            rt_fig.update_layout(
                title="28-Day Rolling CPU Runtime (600s SLA Limit)",
                yaxis_title="Seconds (CPU)",
                height=340,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(rt_fig, width="stretch")

        # Actual measured CPU runtime KPIs (from metadata.json, never static)
        rt1, rt2, rt3 = st.columns(3)
        rt1.metric("Rolling Backtest CPU Time", f"{metadata['rolling_backtest_cpu_sec']:.2f} s")
        rt2.metric("CV Tuning CPU Time", f"{metadata['tuning_cpu_sec']:.2f} s")
        rt3.metric("Total End-to-End CPU Time", f"{metadata['total_cpu_runtime_sec']:.2f} s (< 600s SLA)")

        ml_row = comparison_df[comparison_df["Selected"] == True].iloc[0]  # noqa: E712
        st.markdown(
            f"**Model Selection Justification:** **{ml_row['Model']}** is selected for the planner "
            f"because it achieves the lowest error (**MAE {ml_row['Test MAE']:.2f}**, **RMSE {ml_row['Test RMSE']:.2f}** — "
            f"a **{ml_row['MAE Improvement vs Baseline (%)']:.1f}% MAE reduction** over the baseline), "
            f"runs the 28-day rolling test in **{ml_row['CPU Runtime (s)']:.2f}s on CPU**, "
            f"and supports exact **TreeSHAP** attributions for model-faithful operator explanations."
        )

        st.subheader("Error Breakdown by Operating Condition")
        st.dataframe(segment_df, width="stretch", hide_index=True)

        st.subheader("Main Tuning Results (Pre-Test Rolling Validation)")
        tune_fig = go.Figure()
        tune_fig.add_trace(
            go.Bar(
                x=tuning_df["experiment"],
                y=tuning_df["train_mae"],
                name="Train MAE",
                marker_color="#6e7681",
            )
        )
        tune_fig.add_trace(
            go.Bar(
                x=tuning_df["experiment"],
                y=tuning_df["val_mae"],
                name="Validation MAE",
                marker_color="#1f77b4",
            )
        )
        tune_fig.update_layout(
            title="Pre-Test Rolling CV: Train vs. Validation MAE Across Configurations",
            barmode="group",
            yaxis_title="MAE (Rentals/hr)",
            height=340,
            margin=dict(l=20, r=20, t=45, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(tune_fig, width="stretch")
        st.dataframe(tuning_df, width="stretch", hide_index=True)
        st.caption(
            "Tuning Summary: Moving from compact to extended lags improved Validation MAE (57.88 -> 54.53). "
            "Adding L1/L2 regularization and depth/leaf constraints (num_leaves=40, max_depth=8, min_child_samples=45, "
            "reg_alpha=1.5, reg_lambda=8.0) reduced the train-val overfit gap from 40.09 to 30.61 while keeping "
            "Validation MAE at 54.89 and achieving the best held-out Test RMSE (66.83). "
            "MSTL + ETS was configured with daily (24h) and weekly (168h) seasonalities on a 28-day trailing window."
        )

    with tab3:
        st.subheader("28-Day Quantitative Faithfulness Audit (672 Test Hours)")
        st.dataframe(audit_df, width="stretch", hide_index=True)

        st.subheader("Live Controlled Explanation Validation")
        st.write(
            "Adjust any single factor below to see how the selected LightGBM model responds in real time "
            "and verify that its behavior matches the explanation."
        )

        wf_c1, wf_c2, wf_c3 = st.columns(3)
        with wf_c1:
            ridership_pct = st.slider(
                "Recent 7-Day Ridership (%)",
                min_value=-50,
                max_value=50,
                value=20,
                step=5,
            )
        with wf_c2:
            temp_delta_c = st.slider(
                "Expected Temperature Shift (°C)",
                min_value=-10,
                max_value=10,
                value=0,
                step=1,
            )
        with wf_c3:
            day_type_override = st.selectbox(
                "Day Type",
                options=["Keep Actual", "Workday", "Holiday"],
                index=0,
            )

        res = run_dynamic_whatif(
            ml_model,
            day_df,
            ridership_pct=ridership_pct,
            temp_delta_c=float(temp_delta_c),
            day_type_override=day_type_override,
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Before Total", f"{int(round(res.before_total)):,}")
        c2.metric("After Total", f"{int(round(res.after_total)):,}")
        c3.metric("Observed Shift", f"{int(round(res.delta_total)):+,}")
        c4.metric("Faithfulness Check", "PASSED" if res.faithful else "FAILED")

        if res.faithful:
            st.success(res.summary)
        else:
            st.warning(res.summary)

        wf_fig = go.Figure()
        wf_fig.add_trace(
            go.Scatter(
                x=hour_labels,
                y=res.before_hourly,
                mode="lines",
                name="Original Forecast",
                line=dict(color="#6e7681", width=2, dash="dot"),
            )
        )
        wf_fig.add_trace(
            go.Scatter(
                x=hour_labels,
                y=res.after_hourly,
                mode="lines+markers",
                name="After What-If Change",
                line=dict(color="#1db954", width=3),
            )
        )
        wf_fig.update_layout(
            title=f"Hourly Impact of Controlled Change — {selected_date}",
            xaxis_title="Hour of Day",
            yaxis_title="Predicted Rentals",
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(wf_fig, width="stretch")

        st.divider()
        st.subheader("Forecast-Time Input & Leakage Prevention")
        st.markdown(
            "- **Forecast Origin:** All 24 hourly predictions for Day *D* are generated at **23:00 on Day D-1**.\n"
            "- **Allowed Inputs:** Known calendar attributes for Day *D* (hour, day of week, season, holiday), "
            "historical rental counts from Day *D-1* and earlier, and observed weather from Day *D-1* and earlier.\n"
            "- **Withheld Inputs:** Target-day observed weather and target-day rental counts are never used "
            "in forecasting or explanations."
        )


if __name__ == "__main__":
    main()
