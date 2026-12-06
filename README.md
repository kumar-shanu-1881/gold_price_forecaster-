# Weekly Gold Price Forecaster

A Python and Streamlit project that predicts next week's gold price using market indicators and US economic data.

Instead of predicting raw gold price directly (since prices move like a random walk), the model predicts next week's log return along with 10%, 50%, and 90% quantile bounds, then converts that into USD/oz and INR/10g.

## Why Log Returns?
In `eda/eda.ipynb`, running the ADF test on `data/cleaned_data.csv` gives:
- Raw Gold Price (`GC=F`): p-value = 0.9270 (non-stationary)
- Weekly Gold Log Return: p-value = 0.0000e+00 (stationary)

So predicting log returns works better and avoids just copying last week's price.

## What This Project Does
- Downloads weekly Friday closing prices from Yahoo Finance (`GC=F`, `DX-Y.NYB`, `^TNX`, `^VIX`, `SI=F`, `USDINR=X`) and macro data from FRED (`GDPC1` US GDP and `PCEPILFE` Core PCE).
- Saves cleaned weekly data to `data/cleaned_data.csv`.
- Creates 20 features in `src/feature_engineering.py` (1w/4w/12w returns, 4w/12w gold volatility, gold/silver ratio, GDP YoY growth, Core PCE inflation + 12w change, and week sin/cos).
- Compares XGBoost, LightGBM, and Linear Quantile Regression using 5-fold `TimeSeriesSplit` in `model_selection/train_model.py` and saves the best model to `src/gold_production_pipeline.pkl`.
- Shows the forecast, 80% confidence band, What-If testing inputs, USD/INR currency toggle, and Plotly chart in Streamlit.
- Checks if the saved model is 30+ days old when the app starts and retrains automatically (plus a Force Retrain button in the sidebar).

## Folder Structure
- `app/app.py` - main streamlit app and sidebar
- `app/api.py` - loads data/model, runs predictions, handles retrain check
- `app/main_ui.py` - dashboard UI, what-if inputs, and plotly chart
- `app/tech_stack.py` and `app/about.py` - extra info pages
- `src/data_processing.py` - downloads yahoo finance and FRED data
- `src/feature_engineering.py` - builds the 20 features and target
- `src/gold_production_pipeline.pkl` - saved model artifact
- `model_selection/train_model.py` - trains and compares the 3 models
- `eda/eda.ipynb` - ADF test and correlation heatmap
- `data/cleaned_data.csv` - cleaned weekly dataset
- `run.py` - script to launch streamlit

## How to Run

1. Create and activate virtual environment, then install packages:
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run the app:
```bash
python run.py
```
Or directly:
```bash
streamlit run app/app.py
```

3. Optional standalone commands:
- Refresh dataset: `python -m src.data_processing`
- Check features: `python -m src.feature_engineering`
- Retrain models: `python -m model_selection.train_model`

## Disclaimer
Made for learning and practice only. Not financial or investment advice.
