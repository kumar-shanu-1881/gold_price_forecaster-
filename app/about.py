import streamlit as st


def render_about():
    st.title("About This Project")
    st.markdown("""
    This application forecasts next week's gold price using multivariate macroeconomic indicators rather than relying on raw historical prices alone.

    ### Key Design Choices
    1. **Predicting Log Returns:** Financial prices behave like a random walk. Predicting weekly log returns ($r_{t+1} = \\ln(P_{t+1}/P_t)$) keeps the target stationary and avoids naive lag-copying.
    2. **Zero Lookahead Bias:** Quarterly GDP and monthly Core PCE data are forward-filled onto weekly Friday dates so the model only uses information available at that time.
    3. **Automated Model Selection:** The training pipeline benchmarks XGBoost, LightGBM, and Linear Quantile Regression, deploying whichever achieves the lowest walk-forward RMSE.

    *Disclaimer: This tool is for educational and analytical purposes only and is not financial advice.*
    """)