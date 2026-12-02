# Weekly Gold Price Forecaster

A macro-driven time series forecasting web application built with **Python, Quantile Regression, and Streamlit**. Instead of predicting raw closing prices—which behave like a non-stationary random walk—the pipeline forecasts **next week's gold log return** alongside an **80% prediction interval** using market and macroeconomic indicators, then converts those returns into **USD/oz** and **INR/10g** price levels.

---

## Table of Contents

- [Why Log Returns Instead of Raw Prices?](#why-log-returns-instead-of-raw-prices)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Data Sources & Schema](#data-sources--schema)
- [Feature Engineering](#feature-engineering)
- [Modeling, Validation & Selection](#modeling-validation--selection)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Dashboard Overview](#dashboard-overview)
- [Notes & Known Limitations](#notes--known-limitations)
- [Disclaimer](#disclaimer)

---

## Why Log Returns Instead of Raw Prices?

Financial asset prices typically exhibit non-stationary random-walk behavior. In [`eda/eda.ipynb`](eda/eda.ipynb), an Augmented Dickey-Fuller (ADF) stationarity test on the weekly dataset (`data/cleaned_data.csv`) confirms:

- **Raw Gold Close (`GC=F`):** ADF $p$-value = `0.9270` (non-stationary, $p > 0.05$)
- **Weekly Gold Log Return ($\ln(P_t / P_{t-1})$):** ADF $p$-value = `0.0000e+00` (stationary, $p < 0.05$)

Forecasting next week's log return ($r_{t+1} = \ln(P_{t+1}/P_t)$) keeps the target stationary and prevents models from simply copying the previous week's price.

---

## Key Features

- **Automated Market & Macro Ingestion:** Pulls weekly Friday-close market prices from Yahoo Finance and US macroeconomic series from FRED, saving a clean weekly dataset to `data/cleaned_data.csv`.
- **Zero-Lookahead Feature Pipeline:** Aligns quarterly GDP and monthly Core PCE inflation onto weekly Friday dates via forward-fill (`ffill`) and engineers momentum, volatility, cross-metal ratio, macro, and cyclical calendar features.
- **Walk-Forward Model Benchmarking:** Evaluates **XGBoost**, **LightGBM**, and **Linear Quantile Regression** across 5-fold `TimeSeriesSplit` walk-forward validation against a Naive Random Walk (zero-return) baseline, automatically selecting the lowest-RMSE model.
- **80% Prediction Interval:** Trains quantile models at $\alpha \in \{0.10, 0.50, 0.90\}$ to report a median forecast (`50th` percentile) along with lower (`10th`) and upper (`90th`) bounds.
- **Interactive Streamlit Dashboard:**
  - **Auto-Fetch Latest** and **Manual What-If** simulation modes to stress-test macro shocks.
  - **Currency Toggle** between **USD / oz** (`$`) and **INR / 10g** (`₹`, using `10.0 / 31.1035` troy oz conversion and `USDINR=X`).
  - **Interactive Plotly Chart** with customizable Start/End date pickers (defaulting to the trailing 52 weeks) and model benchmark table.
- **Automatic Staleness Check & Retraining:** Checks `last_trained_date` in `src/gold_production_pipeline.pkl` at session startup and automatically refreshes data and retrains when the model is 30+ days old (plus a manual **Force Retrain Now** trigger in the sidebar).

---

## Project Structure

```text
gold_price_forcast/
├── app/
│   ├── __init__.py
│   ├── api.py                        # Inference, What-If simulation, staleness & retrain helpers
│   ├── app.py                        # Streamlit entry point, sidebar navigation & auto-retrain
│   ├── main_ui.py                    # Forecast dashboard, KPIs, What-If inputs & Plotly chart
│   ├── tech_stack.py                 # Data sources & modeling architecture page
│   └── about.py                      # Methodology & disclaimer page
├── data/
│   └── cleaned_data.csv              # Cleaned weekly Friday-close macro & market dataset
├── eda/
│   └── eda.ipynb                     # ADF stationarity tests & return/macro correlation heatmap
├── model_selection/
│   └── train_model.py                # 5-fold TimeSeriesSplit benchmark & .pkl artifact export
├── src/
│   ├── __init__.py
│   ├── data_processing.py            # Yahoo Finance + FRED weekly ingestion pipeline
│   ├── feature_engineering.py        # Leakage-free feature matrix & target construction
│   └── gold_production_pipeline.pkl  # Serialized winning quantile models & metrics
├── run.py                            # Launcher script (`streamlit run app/app.py`)
├── requirements.txt                  # Python dependencies
├── README.md
└── .gitignore
```

---

## Data Sources & Schema

`src/data_processing.py` fetches historical data starting from `2005-01-01`, resamples market prices to weekly Friday closes (`W-FRI`) with forward-filling for market holidays, and aligns FRED macro indicators without lookahead bias.

| Column | Source | Ticker / Series ID | Frequency & Handling |
| :--- | :--- | :--- | :--- |
| `gold` | Yahoo Finance | `GC=F` | Weekly Friday close (`W-FRI`, `ffill`) |
| `dxy` | Yahoo Finance | `DX-Y.NYB` | Weekly Friday close (`W-FRI`, `ffill`) |
| `yield_10y` | Yahoo Finance | `^TNX` | Weekly Friday close (`W-FRI`, `ffill`) |
| `vix` | Yahoo Finance | `^VIX` | Weekly Friday close (`W-FRI`, `ffill`) |
| `silver` | Yahoo Finance | `SI=F` | Weekly Friday close (`W-FRI`, `ffill`) |
| `usdinr` | Yahoo Finance | `USDINR=X` | Weekly Friday close (`W-FRI`, `ffill`) |
| `us_gdp` | FRED | `GDPC1` | Quarterly Real GDP, reindexed to `W-FRI` via `ffill` |
| `core_pce_rate` | FRED | `PCEPILFE` | Monthly Core PCE converted to YoY `%` (`pct_change(12) * 100`), `ffill` |

---

## Feature Engineering

`src/feature_engineering.py` (`create_features`) transforms `data/cleaned_data.csv` into **20 predictive features** and (during training) the next-week target:

- **Market Momentum (12 features):** 1-week, 4-week, and 12-week cumulative log returns (`_ret_1w`, `_ret_4w`, `_ret_12w`) for `gold`, `dxy`, `yield_10y`, and `vix`.
- **Volatility (2 features):** 4-week and 12-week rolling standard deviation of weekly gold log returns (`gold_vol_4w`, `gold_vol_12w`).
- **Cross-Metal Ratio (1 feature):** `gold_silver_ratio` (`gold / silver`).
- **Macro Fundamentals (3 features):**
  - `us_gdp_yoy` (52-week percentage change of `us_gdp`)
  - `core_pce_rate` (latest YoY Core PCE inflation rate)
  - `core_pce_change_12w` (12-week change in `core_pce_rate`)
- **Seasonality (2 features):** Cyclical ISO week encodings `week_sin` and `week_cos` ($\sin/\cos(2\pi \cdot \text{week}/52)$).
- **Target (`target_next_wk_ret`):** Next week's gold log return (`returns["gold"].shift(-1)`).

---

## Modeling, Validation & Selection

`model_selection/train_model.py` benchmarks three candidate model families at the median quantile ($\alpha = 0.50$) using 5-fold Walk-Forward Validation (`TimeSeriesSplit(n_splits=5)`):

1. **XGBoost:** `XGBRegressor(objective="reg:quantileerror", n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, random_state=42)`
2. **LightGBM:** `LGBMRegressor(objective="quantile", n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, random_state=42)`
3. **Linear Quantile:** `make_pipeline(StandardScaler(), QuantileRegressor(quantile=alpha, alpha=0.01, solver="highs"))`

### Evaluation Metrics

Each model is scored across the 5 walk-forward folds using:
- **RMSE** vs. **Naive Random Walk RMSE** (predicting `0` log return)
- **Theil's U** ($\text{RMSE} / \text{Naive RMSE}$, where $< 1.0$ outperforms the random-walk baseline)
- **Directional Accuracy (%)** (percentage of weeks where the predicted return sign matches the actual return sign)

The candidate with the **lowest walk-forward RMSE** is selected and retrained across quantiles `0.10`, `0.50`, and `0.90` on all available feature rows, then saved via `joblib` to `src/gold_production_pipeline.pkl`.

---

## Getting Started

### Prerequisites

- Python 3.10+ (developed with Python 3.12)
- Internet access for fetching live market data (`yfinance`) and FRED macroeconomic series

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kumar-shanu-1881/gold_price_forecaster-.git
   cd gold_price_forecaster-
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install lightgbm
   ```
   > **Note:** `model_selection/train_model.py` imports `lightgbm` (`LGBMRegressor`), which is not listed in `requirements.txt`, so install it explicitly before running training or retraining.

---

## Usage

### 1. Launch the Web App

Run directly from the project root using the launcher script:

```bash
python run.py
```

Or invoke Streamlit directly:

```bash
streamlit run app/app.py
```

### 2. Refresh Data & Retrain Standalone (Optional)

To refresh `data/cleaned_data.csv` from Yahoo Finance and FRED:

```bash
python -m src.data_processing
```

To inspect the generated feature matrix shape and columns:

```bash
python -m src.feature_engineering
```

To re-run walk-forward benchmarking and regenerate `src/gold_production_pipeline.pkl`:

```bash
python -m model_selection.train_model
```

> **Note:** `model_selection/train_model.py` contains a local `os.chdir(...)` path near the top of the file; update or remove that line if running from a different directory path.

---

## Dashboard Overview

- **Forecast Dashboard:**
  - Switch between **Auto-Fetch Latest** and **Manual What-If** (adjust Gold, DXY, US 10Y Yield, VIX, Silver, USD/INR, US Real GDP, and Core PCE YoY).
  - Toggle display currency between **USD / oz** and **INR / 10g**.
  - Inspect KPI cards for Base Close, Next Week Median Forecast (`%` delta), 80% Confidence Band, and Best Model Directional Accuracy.
  - Explore historical prices and the next-week forecast band on an interactive Plotly chart with custom Start/End date pickers, plus an expandable **Walk-Forward Model Comparison** table.
- **Sidebar Controls:** View model `Last Trained` date, countdown to next 30-day auto-retrain, and a **Force Retrain Now** button.
- **Tech Stack & About Pages:** Built-in documentation covering data sources, modeling choices, and assumptions.

---

## Notes & Known Limitations

- **FRED & Yahoo Finance Availability:** Refreshing data and retraining require live network access to Yahoo Finance and `fred.stlouisfed.org`.
- **Macro Release Lag:** GDP (`GDPC1`) and Core PCE (`PCEPILFE`) are published at quarterly/monthly frequencies and forward-filled to weekly Friday closes; recent weeks inherit the latest published macro print until the next release.
- **Environment Path in Training Script:** Remember to remove or adjust the `os.chdir(...)` call in `model_selection/train_model.py` when deploying to another machine or cloud environment (e.g., Streamlit Community Cloud).

---

## Disclaimer

This project is built strictly for **educational, analytical, and portfolio demonstration purposes**. It does **not** constitute financial, investment, or trading advice.
