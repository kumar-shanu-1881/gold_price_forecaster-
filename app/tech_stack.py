import streamlit as st


def render_tech_stack():
    st.title("Tech Stack & Architecture")

    st.subheader("Data Sources")
    st.markdown("""
    - **Yahoo Finance (`yfinance`):** Gold (`GC=F`), US Dollar Index (`DX-Y.NYB`), 10Y Treasury Yield (`^TNX`), VIX (`^VIX`), Silver (`SI=F`), and `USDINR=X`.
    - **FRED (Federal Reserve Economic Data):** US Real GDP (`GDPC1`) and Core PCE Inflation (`PCEPILFE`).
    """)

    st.subheader("Modeling & Validation")
    st.markdown("""
    - **Candidate Models:** XGBoost, LightGBM, and Linear Quantile Regressor.
    - **Uncertainty Estimation:** Quantile regression at $\\alpha = 0.10, 0.50, 0.90$ for an 80% prediction interval.
    - **Validation:** 5-fold Walk-Forward Validation (`TimeSeriesSplit`) benchmarked against a Naive Random Walk.
    """)

    st.subheader("Application Layer")
    st.markdown("""
    - **Frontend & Routing:** Streamlit + Plotly
    - **Serialization:** Joblib (`src/gold_production_pipeline.pkl`)
    """)