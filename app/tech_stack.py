import streamlit as st

# notes for tech stack tab

def show_tech_stack():
    st.title("Tech Stack & Architecture")

    st.subheader("Data Sources")
    st.markdown("""
    - **Yahoo Finance (`yfinance`):** Gold (`GC=F`), US Dollar Index (`DX-Y.NYB`), 10Y Treasury Yield (`^TNX`), VIX (`^VIX`), Silver (`SI=F`), and `USDINR=X`.
    - **FRED (Federal Reserve Economic Data):** US Real GDP (`GDPC1`) and Core PCE Inflation (`PCEPILFE`).
    """)

    st.subheader("Models & Testing")
    st.markdown("""
    - **Models Tested:** XGBoost, LightGBM, and Linear Quantile Regressor.
    - **Prediction Range:** Quantile regression at 0.10, 0.50, and 0.90 to get an 80% range.
    - **Validation:** 5-fold `TimeSeriesSplit` compared against a simple zero-return baseline.
    """)

    st.subheader("App & Saving")
    st.markdown("""
    - **Frontend:** Streamlit and Plotly
    - **Model Saving:** Joblib (`src/gold_production_pipeline.pkl`)
    """)
