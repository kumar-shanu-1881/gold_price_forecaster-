# 🪙 Weekly Gold Price Forecaster

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://goldpriceforecaster.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Quantile%20ML-blue.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-ML-9cf.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**🌐 Live Demo:** [https://goldpriceforecaster.streamlit.app/](https://goldpriceforecaster.streamlit.app/)

A machine learning–powered web application that forecasts **next week's gold price** along with an **80% confidence interval** using global market indicators and US macroeconomic data. Instead of predicting raw gold prices directly (which behave like a non-stationary random walk), the pipeline predicts **next week's log return** across the 10th, 50th, and 90th quantiles and converts the forecasts into **USD / oz** and **INR / 10g**.

✔ Verified non-stationarity via ADF test (`p = 0.9270` raw price vs `p = 0.0000e+00` log returns)  
✔ Built an automated weekly data pipeline combining Yahoo Finance (`yfinance`) and FRED macro series  
✔ Engineered **20 leakage-free features** across momentum, volatility, cross-asset ratios, macro growth/inflation, and seasonality  
✔ Compared 3 quantile regression models using 5-fold `TimeSeriesSplit` walk-forward validation  
✔ Selected **XGBoost** as the production model with the lowest RMSE (`0.02354`) and **55.36% directional accuracy**  
✔ Built an interactive **Streamlit + Plotly** dashboard with **What-If scenario simulation** and **30-day auto-retraining**  

---

# 📌 Project Overview

Gold prices exhibit strong non-stationary random-walk behavior, meaning naive models trained on raw price levels tend to simply echo the most recent closing price. This project solves that problem by transforming gold prices into stationary weekly log returns and modeling both the expected median move and uncertainty bounds using **quantile regression**.

The application combines:

- 🧠 Quantile Machine Learning (XGBoost, LightGBM, Linear Quantile Regression)
- 🖥️ Interactive Streamlit & Plotly Dashboard
- 📊 Market & Macroeconomic Feature Engineering (20 features)
- ⏳ Leakage-Free Time-Series Validation (`TimeSeriesSplit`)
- 🔄 Automated 30-Day Model Staleness Detection & Retraining

---

# 🚀 Key Features

- Forecasts next week's **median gold price** alongside an **80% confidence band** (`q10` to `q90`).
- Supports instant currency switching between **USD / oz** and **INR / 10g** (`10 / 31.1035` troy oz conversion with `USDINR=X`).
- **Auto-Fetch Latest** mode and **Manual What-If** mode to simulate custom values for Gold, DXY, 10Y Yield, VIX, Silver, USD/INR, US Real GDP, and Core PCE.
- Automated data ingestion from **Yahoo Finance** and **FRED** resampled to weekly Friday closes (`W-FRI`).
- Leakage-free macro alignment via forward-filling quarterly GDP and monthly Core PCE onto weekly dates.
- Interactive **Plotly** time-series visualization with custom date-range filtering and walk-forward model comparison table.
- Automatic **30-day staleness check** at app startup plus a **Force Retrain Now** button in the sidebar.

---

# 🤖 Machine Learning Pipeline

## Data Preprocessing & Stationarity

- Downloads daily market closes from Yahoo Finance (`GC=F`, `DX-Y.NYB`, `^TNX`, `^VIX`, `SI=F`, `USDINR=X`) starting `2005-01-01`.
- Resamples daily prices to weekly Friday closes (`W-FRI`) and forward-fills market holidays.
- Fetches US Real GDP (`GDPC1`) and Core PCE (`PCEPILFE`, converted to 12-month YoY %) from FRED and forward-fills onto weekly Friday dates so the model never peeks at unreleased future macro prints.
- Stationarity verified in [`eda/eda.ipynb`](eda/eda.ipynb) using the Augmented Dickey-Fuller (ADF) test:
  - Raw Gold Price (`GC=F`): `p-value = 0.9270` (non-stationary)
  - Weekly Gold Log Return: `p-value = 0.0000e+00` (stationary)

## Feature Engineering

The following **20 custom features** are built in [`src/feature_engineering.py`](src/feature_engineering.py):

- ✅ **Momentum Log Returns (12 features):** 1-week, 4-week, and 12-week cumulative log returns for `gold`, `dxy`, `yield_10y`, and `vix` (`*_ret_1w`, `*_ret_4w`, `*_ret_12w`).
- ✅ **Volatility & Cross-Metal Ratio (3 features):** `gold_vol_4w` (1-month rolling std), `gold_vol_12w` (3-month rolling std), and `gold_silver_ratio` (`gold / silver`).
- ✅ **Macroeconomic Indicators (3 features):** `us_gdp_yoy` (52-week YoY Real GDP growth %), `core_pce_rate` (Core PCE YoY %), and `core_pce_change_12w` (12-week inflation trend).
- ✅ **Cyclical Seasonality (2 features):** `week_sin` and `week_cos` encoding ISO calendar week (`2π * week / 52`).

**Target Variable:** `target_next_wk_ret` — next week's gold log return (`log_returns["gold"].shift(-1)`).

---

# 📈 Model Selection

Three quantile regression algorithms were evaluated in [`model_selection/train_model.py`](model_selection/train_model.py) using 5-fold walk-forward `TimeSeriesSplit` and compared against a zero-return random-walk baseline (`Naive RMSE = 0.02263`):

- **XGBoost** (`objective="reg:quantileerror"`)
- **LightGBM** (`objective="quantile"`)
- **Linear Quantile Regression** (`StandardScaler` + `QuantileRegressor` with `highs` solver)

After comparing walk-forward RMSE, Theil's U statistic, and directional accuracy across all 5 time-series folds, **XGBoost** was automatically selected as the production model because it achieved the **lowest RMSE (0.02354)**, **lowest Theil's U (1.04020)**, and **highest directional accuracy (55.36%)**.

| Model | Walk-Forward RMSE | Naive Baseline RMSE | Theil's U | Directional Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost** ✅ | **0.02354** | 0.02263 | **1.04020** | **55.36%** |
| LightGBM | 0.02364 | 0.02263 | 1.04424 | 54.59% |
| LinearQuantile | 0.02436 | 0.02263 | 1.07600 | 54.14% |

The winning model is retrained on the full feature dataset for quantiles `0.10`, `0.50`, and `0.90` and persisted to `src/gold_production_pipeline.pkl`.

---

# 📊 Final Model Performance

## XGBoost Quantile Regressor (Production Model)

| Metric | Score |
| :--- | :--- |
| Walk-Forward RMSE (Median `q50`) | **0.02354** |
| Naive Zero-Return Baseline RMSE | **0.02263** |
| Theil's U Statistic (`RMSE / Naive RMSE`) | **1.04020** |
| Directional Accuracy | **55.36%** |
| Quantile Bounds Predicted | **0.10 / 0.50 / 0.90 (80% Band)** |

> **Note:** Weekly financial returns are inherently noisy (which is why naive zero-return has a tight RMSE of `0.02263`). Predicting quantile bounds alongside directional accuracy (`55.36%`) provides practical risk-aware price ranges rather than a single fragile point estimate.

---

# 🛠️ Model Configuration & Validation

Three separate `XGBRegressor` instances are trained for `quantile_alpha` ∈ `{0.10, 0.50, 0.90}`:

```python
XGBRegressor(
    objective="reg:quantileerror",
    quantile_alpha=q_value,  # 0.10, 0.50, 0.90
    n_estimators=200,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
)
```

Validation Setup:

- **5-Fold `TimeSeriesSplit`** (strictly chronological train/test splits)
- **Benchmark:** Zero-return naive random-walk baseline
- **Selection Metric:** Lowest average walk-forward **RMSE**

---

# 🏗️ System Architecture

```text
     ┌──────────────────────────────────────────────────────────┐
     │            External Data Sources (Live APIs)             │
     │   Yahoo Finance (GC=F, DXY, ^TNX, ^VIX, SI=F, USDINR=X)  │
     │   FRED Macro Data (GDPC1 Real GDP, PCEPILFE Core PCE)    │
     └────────────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
     ┌──────────────────────────────────────────────────────────┐
     │               Data & Feature Pipeline (src/)             │
     │  data_processing.py ──► cleaned_data.csv                 │
     │  feature_engineering.py ──► 20 Stationarized Features    │
     └────────────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
     ┌──────────────────────────────────────────────────────────┐
     │        Model Selection & Persistence (model_selection/)  │
     │  train_model.py (5-Fold TimeSeriesSplit)                 │
     │  ──► src/gold_production_pipeline.pkl (XGB q10/q50/q90)  │
     └────────────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
     ┌──────────────────────────────────────────────────────────┐
     │             Inference & Retrain Engine (app/api.py)      │
     │  • 30-day model staleness check & auto-retrain           │
     │  • What-If override & USD/oz ⇄ INR/10g conversion        │
     └────────────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
     ┌──────────────────────────────────────────────────────────┐
     │             Streamlit Web UI & Plotly (Port 8501)        │
     │  app.py • main_ui.py • tech_stack.py • about.py          │
     └──────────────────────────────────────────────────────────┘
```

---

## Current Limitations

- Weekly macro series (`GDPC1` quarterly, `PCEPILFE` monthly) are forward-filled and subject to official release revisions.
- Weekly financial returns carry high irreducible market noise (geopolitical shocks, central bank surprises).
- Predictions are for educational and research purposes only — not financial or investment advice.

---

# 📂 Project Structure

```text
gold_price_forcast/
│
├── app/
│   ├── __init__.py
│   ├── app.py                        # Streamlit entry point, navigation & 30-day auto-retrain check
│   ├── api.py                        # Model loading, inference engine & retrain orchestration
│   ├── main_ui.py                    # Forecast dashboard, KPIs, What-If inputs & Plotly chart
│   ├── tech_stack.py                 # Tech Stack & Architecture tab
│   └── about.py                      # About & Methodology tab
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py            # Downloads & cleans Yahoo Finance + FRED weekly data
│   ├── feature_engineering.py        # Builds 20 stationary features & next-week log return target
│   └── gold_production_pipeline.pkl  # Saved production XGBoost quantile models & metrics
│
├── model_selection/
│   └── train_model.py                # 5-fold TimeSeriesSplit comparison & full retraining
│
├── eda/
│   └── eda.ipynb                     # ADF stationarity tests & return/macro correlation heatmap
│
├── data/
│   └── cleaned_data.csv              # Cleaned weekly Friday dataset (2005–present)
│
├── run.py                            # Launcher script to start Streamlit via subprocess
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 💻 Technologies Used

### Programming Language

- Python 3.10+

### Machine Learning & Statistics

- XGBoost (`XGBRegressor` with `reg:quantileerror`)
- LightGBM (`LGBMRegressor` with `quantile`)
- Scikit-Learn (`QuantileRegressor`, `StandardScaler`, `TimeSeriesSplit`)
- Statsmodels (Augmented Dickey-Fuller stationarity testing)

### Data Ingestion & Processing

- Pandas
- NumPy
- yfinance (Yahoo Finance market data)
- FRED CSV API (`GDPC1`, `PCEPILFE`)

### Frontend & Visualization

- Streamlit
- Plotly
- Matplotlib & Seaborn (EDA)

### Model Persistence

- Joblib

---

## Core Inference Engine (`app/api.py`)

Key backend functions powering the Streamlit UI:

- `predict_next_week(custom_values=None)` — Loads `data/cleaned_data.csv` and `src/gold_production_pipeline.pkl`, optionally applies manual What-If overrides to the latest row, computes the 20 features, predicts `0.10`, `0.50`, and `0.90` log returns, and converts them to `USD / oz` and `INR / 10g`.
- `check_model_info(limit_days=30)` — Checks `last_trained_date` and flags `is_stale` if the model is 30+ days old.
- `retrain_if_needed()` / `run_retrain()` — Refreshes market & FRED data and reruns full model comparison and training.

Sample prediction output structure returned by `predict_next_week()` (illustrative forecast values):

```json
{
    "as_of_date": "2026-12-04",
    "current_usd_oz": 3651.10,
    "current_inr_10g": 109124.53,
    "forecast": {
        "low":    {"usd_oz": 3550.00, "inr_10g": 106102.00},
        "median": {"usd_oz": 3665.00, "inr_10g": 109539.00},
        "high":   {"usd_oz": 3780.00, "inr_10g": 112976.00}
    },
    "best_model": "XGBoost"
}
```

---

# ⚡ Installation

Clone the repository:

```bash
git clone https://github.com/kumar-shanu-1881/gold_price_forecaster-.git

cd gold_price_forecaster-
```

Create a virtual environment and install dependencies:

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

# ▶️ Running the Project

## Step 1: Refresh the dataset (optional — `data/cleaned_data.csv` is included)

```bash
python -m src.data_processing
```

## Step 2: Verify feature engineering (optional)

```bash
python -m src.feature_engineering
```

## Step 3: Train and select the best model (optional — `gold_production_pipeline.pkl` is included)

```bash
python -m model_selection.train_model
```

This generates:

```text
src/gold_production_pipeline.pkl
```

## Step 4: Launch the Streamlit application

```bash
python run.py
```

Or launch Streamlit directly:

```bash
streamlit run app/app.py
```

Open your browser at:

```text
http://localhost:8501
```

---

# 📥 Example Input (What-If Simulation)

In **Manual What-If** mode, the dashboard pre-fills the latest weekly market & macro row (e.g., `2026-12-04`) so you can test shocks to any indicator:

| Feature | Example Value | Description |
| :--- | :--- | :--- |
| `gold` | `3651.10` | Gold Futures (`GC=F`) USD / oz |
| `dxy` | `104.74` | US Dollar Index (`DX-Y.NYB`) |
| `yield_10y` | `5.05` | US 10-Year Treasury Yield (`^TNX`, %) |
| `vix` | `19.80` | CBOE Volatility Index (`^VIX`) |
| `silver` | `43.94` | Silver Futures (`SI=F`) USD / oz |
| `usdinr` | `92.96` | USD / INR Exchange Rate (`USDINR=X`) |
| `us_gdp` | `24665.2` | US Real GDP (`GDPC1`, Billions of Chained $) |
| `core_pce_rate` | `3.26` | US Core PCE YoY Inflation (`PCEPILFE`, %) |

---

# 📊 Dataset

- **Sources:** Yahoo Finance (`yfinance`) & FRED (Federal Reserve Economic Data)
- **Records:** `1,144` weekly Friday rows (`2005-01-07` to `2026-12-04`)
- **Raw Columns:** `gold`, `dxy`, `yield_10y`, `vix`, `silver`, `usdinr`, `us_gdp`, `core_pce_rate`
- **Target Variable:** `target_next_wk_ret` (next week's gold log return)

---

# 🎯 Future Improvements

- SHAP-based feature importance and forecast explainability
- Rolling / expanding window hyperparameter tuning
- Multi-horizon forecasting (1-week, 2-week, 4-week)
- Automated CI/CD scheduled weekly data refresh & model retraining
- Docker containerization and additional cloud deployment (Render / AWS)
- Backtesting dashboard with cumulative strategy & interval coverage metrics (`q10–q90` hit rate)

---

# 👨‍💻 Author

**Kumar Shanu**

Machine Learning • Python • Data Science • Full Stack Development

---

# 📜 License

This project is licensed under the MIT License.

> *Disclaimer: Built for educational and learning purposes only. Forecasts do not constitute financial or investment advice.*
