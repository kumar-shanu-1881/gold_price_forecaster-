# Weekly Gold Price Forecaster

A macro-driven time series forecasting web application built with **Python, Quantile Regression, and Streamlit**. Instead of predicting raw closing prices (which behave like a random walk), the pipeline forecasts **next week's log return** with an **80% confidence interval** using live market and macroeconomic indicators.

## Key Features
- **Live Macro Data Pipeline:** Automatically fetches weekly Friday-close prices from Yahoo Finance (`GC=F`, `DX-Y.NYB`, `^TNX`, `^VIX`, `SI=F`, `USDINR=X`) and macroeconomic series from FRED (US Real GDP `GDPC1` and Core PCE Inflation `PCEPILFE`).
- **Leakage-Free Feature Engineering:** Computes 1w/4w/12w log returns, rolling volatility, Gold-to-Silver ratio, YoY GDP growth, Core PCE changes, and cyclical week-of-year encodings ($\sin/\cos$) using forward-filled macro data to prevent lookahead bias.
- **Automated Model Selection:** Benchmarks **XGBoost**, **LightGBM**, and **Linear Quantile Regression** via 5-fold Walk-Forward Validation (`TimeSeriesSplit`) against a Naive Random Walk baseline, automatically deploying the lowest-RMSE model.
- **Uncertainty Bands:** Trains 10th, 50th, and 90th percentile quantile models to output a median forecast alongside an 80% prediction interval.
- **Interactive Dashboard:**
  - **Auto-Fetch Mode** for live weekly forecasts and **Manual What-If Mode** to simulate macro shocks.
  - **Currency Toggle:** Switch seamlessly between **USD/oz** and **INR/10g**.
  - **Custom Date Range Chart:** Interactive Plotly chart with Start/End date pickers.
- **Auto-Retraining:** Checks the saved model's `last_trained_date` on startup and automatically fetches fresh data and retrains if the model is older than 30 days.

---

## Project Architecture

```text
gold_price_forcast/
├── app/
│   ├── api.py                    # Inference, What-If simulation & staleness checks
│   ├── app.py                    # Streamlit entry point, sidebar router & auto-retrain
│   ├── main_ui.py                # Forecast dashboard, KPIs & Plotly chart
│   ├── tech_stack.py             # Data sources & modeling stack overview
│   └── about.py                  # Methodology & disclaimer
├── src/
│   ├── data_processing.py        # Yahoo Finance + FRED weekly data ingestion
│   ├── feature_engineering.py    # Leakage-free feature generation
│   ├── train_model.py            # Walk-forward CV, model comparison & .pkl export
│   ├── gold_production_pipeline.pkl
│   └── __init__.py
├── data/
│   └── cleaned_data.csv          # Cleaned weekly macro dataset
├── run.py                        # One-command launcher
├── requirements.txt
├── README.md
└── .gitignore