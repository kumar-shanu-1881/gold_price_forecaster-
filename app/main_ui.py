import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from api import oz_to_10g, predict_next_week, read_gold_csv
from src.data_processing import get_and_save_data


def show_dashboard():
    st.title("Weekly Gold Price Forecaster")
    st.caption("Next week gold price prediction using market and US macro data")

    top_col1, top_col2, top_col3 = st.columns([2, 2, 1])
    input_mode = top_col1.radio("Input Mode", ["Auto-Fetch Latest", "Manual What-If"], horizontal=True)
    money_unit = top_col2.radio("Currency", ["USD / oz", "INR / 10g"], horizontal=True)

    if top_col3.button("Refresh Data"):
        with st.spinner("Fetching latest data from Yahoo Finance & FRED..."):
            get_and_save_data()
        st.success("Data updated!")
        st.rerun()

    # What-if testing boxes
    user_inputs = None
    if input_mode == "Manual What-If":
        gold_table = read_gold_csv()
        last_row = gold_table.iloc[-1]

        st.subheader("Change Indicator Values (What-If Testing)")
        box1, box2, box3, box4 = st.columns(4)

        val_gold = box1.number_input("Gold (USD/oz)", value=round(float(last_row["gold"]), 2), step=10.0)
        val_dxy = box2.number_input("US Dollar Index (DXY)", value=round(float(last_row["dxy"]), 2), step=0.5)
        val_yield = box3.number_input("US 10Y Yield (%)", value=round(float(last_row["yield_10y"]), 2), step=0.1)
        val_vix = box4.number_input("VIX Volatility", value=round(float(last_row["vix"]), 2), step=1.0)
        val_silver = box1.number_input("Silver (USD/oz)", value=round(float(last_row["silver"]), 2), step=0.5)
        val_usdinr = box2.number_input("USD / INR", value=round(float(last_row["usdinr"]), 2), step=0.25)
        val_gdp = box3.number_input("US Real GDP", value=round(float(last_row["us_gdp"]), 1), step=50.0)
        val_pce = box4.number_input("Core PCE YoY (%)", value=round(float(last_row["core_pce_rate"]), 2), step=0.1)

        user_inputs = {
            "gold": val_gold,
            "dxy": val_dxy,
            "yield_10y": val_yield,
            "vix": val_vix,
            "silver": val_silver,
            "usdinr": val_usdinr,
            "us_gdp": val_gdp,
            "core_pce_rate": val_pce,
        }

    result = predict_next_week(custom_values=user_inputs)

    if money_unit == "USD / oz":
        price_key = "usd_oz"
        base_key = "current_usd_oz"
        money_sign = "$"
    else:
        price_key = "inr_10g"
        base_key = "current_inr_10g"
        money_sign = "₹"

    base_price = result[base_key]
    median_price = result["forecast"]["median"][price_key]
    low_price = result["forecast"]["low"][price_key]
    high_price = result["forecast"]["high"][price_key]
    change_pct = ((median_price - base_price) / base_price) * 100

    # --- KPI boxes ---
    st.markdown("---")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    kpi1.metric(f"Base Close ({result['as_of_date']})", f"{money_sign}{base_price:,.2f}")
    kpi2.metric("Next Week Forecast", f"{money_sign}{median_price:,.2f}", f"{change_pct:+.2f}%")
    kpi3.metric("80% Confidence Band", f"{money_sign}{low_price:,.0f} - {money_sign}{high_price:,.0f}")
    kpi4.metric(f"Best Model ({result['best_model']})", f"{result['metrics']['dir_acc']:.1f}% Dir. Acc.")


    # --- Plotly Chart ---
    full_table = result["df"]
    min_day = full_table.index.min().date()
    max_day = full_table.index.max().date()
    one_year_back = (full_table.index.max() - pd.Timedelta(weeks=52)).date()
    default_start = max(min_day, one_year_back)

    date_col1, date_col2 = st.columns(2)
    start_day = date_col1.date_input("Start Date", value=default_start, min_value=min_day, max_value=max_day)
    end_day = date_col2.date_input("End Date", value=max_day, min_value=min_day, max_value=max_day)

    if start_day > end_day:
        st.warning("Start Date must be before End Date.")
    else:
        filtered_df = full_table.loc[pd.Timestamp(start_day):pd.Timestamp(end_day)]

        if price_key == "usd_oz":
            price_series = filtered_df["gold"]
        else:
            price_series = filtered_df["gold"] * oz_to_10g * filtered_df["usdinr"]

        next_week_day = full_table.index[-1] + pd.Timedelta(days=7)

        chart = go.Figure()
        # st.line_chart(price_series)   # used st.line_chart first, switched to plotly for forecast marker
        chart.add_trace(go.Scatter(
            x=filtered_df.index,
            y=price_series,
            mode="lines",
            name="Actual Weekly Close",
        ))

        if end_day >= max_day and not filtered_df.empty:
            chart.add_trace(go.Scatter(
                x=[filtered_df.index[-1], next_week_day],
                y=[price_series.iloc[-1], median_price],
                mode="lines+markers",
                name="Median Forecast",
                line=dict(dash="dash", color="orange"),
            ))
            chart.add_trace(go.Scatter(
                x=[next_week_day, next_week_day],
                y=[low_price, high_price],
                mode="lines+markers",
                name="80% Confidence Interval",
                line=dict(color="red", width=3),
            ))

        chart.update_layout(
            title=f"Gold Price ({money_unit}) - {start_day} to {end_day}",
            xaxis_title="Date",
            yaxis_title=money_unit,
            hovermode="x unified",
        )
        # chart.update_layout(template="plotly_dark")  # looked weird with light background
        st.plotly_chart(chart, use_container_width=True)

    with st.expander("View Walk-Forward Model Comparison"):
        score_df = pd.DataFrame(result["comparison"]).T
        st.dataframe(score_df.style.format("{:.5f}"), use_container_width=True)
