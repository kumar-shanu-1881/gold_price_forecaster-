import streamlit as st


def show_about_page():
    st.title("About This Project")
    st.markdown("""
    This app predicts next week's gold price using market indicators and US economic data instead of just looking at past gold prices.

    ### Main Ideas Used
    1. **Predicting Log Returns:** Gold price keeps going up and down like a random walk. So instead of predicting the raw price directly, the model predicts next week's log return and then converts it back to price.
    2. **No Future Data Leakage:** Quarterly GDP and monthly Core PCE inflation are forward-filled to weekly Friday dates so the model only sees data that was already out at that time.
    3. **Auto Model Selection:** The training script tests XGBoost, LightGBM, and Linear Quantile Regression, and saves whichever gets the lowest RMSE.

    *Disclaimer: This project is only for learning and practice, not financial advice.*
    """)
