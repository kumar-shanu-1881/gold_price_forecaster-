import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from api import TROY_OZ_TO_10G, get_weekly_forecast, load_data
from src.data_processing import fetch_and_clean_data


def render_main_ui():
    st.title("Weekly Gold Price Forecaster")
    st.caption("Macro-Driven Time Series Forecasting with Quantile Regression")

    # Top controls
    col_mode, col_curr, col_btn = st.columns([2, 2, 1])
    mode = col_mode.radio("Input Mode", ["Auto-Fetch Latest", "Manual What-If"], horizontal=True)
    currency = col_curr.radio("Currency", ["USD / oz", "INR / 10g"], horizontal=True)

    if col_btn.button("Refresh Data"):
        with st.spinner("Fetching latest Yahoo Finance & FRED data..."):
            fetch_and_clean_data()
        st.success("Market data updated.")
        st.rerun()

    # Optional Manual What-If inputs pre-filled with the latest real-world row
    overrides = None
    if mode == "Manual What-If":
        latest = load_data().iloc[-1]
        st.subheader("Adjust Macro Indicators (What-If Simulation)")
        c1, c2, c3, c4 = st.columns(4)
        overrides = {
            "gold": c1.number_input("Gold (USD/oz)", value=float(round(latest["gold"], 2)), step=10.0),
            "dxy": c2.number_input("US Dollar Index (DXY)", value=float(round(latest["dxy"], 2)), step=0.5),
            "yield_10y": c3.number_input("US 10Y Yield (%)", value=float(round(latest["yield_10y"], 2)), step=0.1),
            "vix": c4.number_input("VIX Volatility", value=float(round(latest["vix"], 2)), step=1.0),
            "silver": c1.number_input("Silver (USD/oz)", value=float(round(latest["silver"], 2)), step=0.5),
            "usdinr": c2.number_input("USD / INR", value=float(round(latest["usdinr"], 2)), step=0.25),
            "us_gdp": c3.number_input("US Real GDP", value=float(round(latest["us_gdp"], 1)), step=50.0),
            "core_pce_rate": c4.number_input("Core PCE YoY (%)", value=float(round(latest["core_pce_rate"], 2)), step=0.1),
        }

    res = get_weekly_forecast(overrides=overrides)
    key = "usd_oz" if currency == "USD / oz" else "inr_10g"
    curr_key = "current_usd_oz" if currency == "USD / oz" else "current_inr_10g"
    symbol = "$" if currency == "USD / oz" else "₹"

    current_val = res[curr_key]
    med_val = res["forecast"]["median"][key]
    low_val = res["forecast"]["low"][key]
    high_val = res["forecast"]["high"][key]
    pct_diff = ((med_val - current_val) / current_val) * 100

    # KPI Cards
    st.markdown("---")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Base Close ({res['as_of_date']})", f"{symbol}{current_val:,.2f}")
    k2.metric("Next Week Forecast", f"{symbol}{med_val:,.2f}", f"{pct_diff:+.2f}%")
    k3.metric("80% Confidence Band", f"{symbol}{low_val:,.0f} – {symbol}{high_val:,.0f}")
    k4.metric(f"Best Model ({res['best_model']})", f"{res['metrics']['dir_acc']:.1f}% Dir. Acc.")

    # Interactive Forecast Chart with Custom Date Range
    full_df = res["df"]
    min_date = full_df.index.min().date()
    max_date = full_df.index.max().date()
    default_start = max(min_date, (full_df.index.max() - pd.Timedelta(weeks=52)).date())

    d1, d2 = st.columns(2)
    start_date = d1.date_input("Start Date", value=default_start, min_value=min_date, max_value=max_date)
    end_date = d2.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)

    if start_date > end_date:
        st.warning("Start Date must be before End Date.")
    else:
        hist = full_df.loc[pd.Timestamp(start_date):pd.Timestamp(end_date)]
        y_hist = hist["gold"] if key == "usd_oz" else hist["gold"] * TROY_OZ_TO_10G * hist["usdinr"]
        next_date = full_df.index[-1] + pd.Timedelta(days=7)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=y_hist, mode="lines", name="Actual Weekly Close"))

        # Show next-week forecast when the selected range includes the latest week
        if end_date >= max_date and not hist.empty:
            fig.add_trace(go.Scatter(
                x=[hist.index[-1], next_date],
                y=[y_hist.iloc[-1], med_val],
                mode="lines+markers",
                name="Median Forecast",
                line=dict(dash="dash", color="orange"),
            ))
            fig.add_trace(go.Scatter(
                x=[next_date, next_date],
                y=[low_val, high_val],
                mode="lines+markers",
                name="80% Confidence Interval",
                line=dict(color="red", width=3),
            ))

        fig.update_layout(
            title=f"Gold Price ({currency}) — {start_date} to {end_date}",
            xaxis_title="Date",
            yaxis_title=currency,
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Model Benchmark Table
    with st.expander("View Walk-Forward Model Comparison"):
        comp_df = pd.DataFrame(res["comparison"]).T
        st.dataframe(comp_df.style.format("{:.5f}"), use_container_width=True)