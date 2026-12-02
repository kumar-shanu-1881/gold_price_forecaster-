import os
import pandas as pd
import yfinance as yf

# Market tickers from Yahoo Finance
TICKERS = {
    "gold": "GC=F",
    "dxy": "DX-Y.NYB",
    "yield_10y": "^TNX",
    "vix": "^VIX",
    "silver": "SI=F",
    "usdinr": "USDINR=X",
}


def fetch_fred_series(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    s = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
    return s.dropna()


def fetch_and_clean_data(start_date="2005-01-01", save_path="data/cleaned_data.csv"):
    print(f"Fetching market data from {start_date}...")
    raw = yf.download(list(TICKERS.values()), start=start_date, auto_adjust=True, progress=False)

    # Grab just the Close prices (yfinance returns MultiIndex for multiple tickers)
    df = raw["Close"].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()

    # Rename ticker codes to readable column names and fix column order
    df.rename(columns={v: k for k, v in TICKERS.items()}, inplace=True)
    df = df[list(TICKERS.keys())]

    # Align market data to Friday close and fill holiday gaps
    weekly_df = df.resample("W-FRI").last().ffill()

    # Pull US Real GDP (quarterly) and Core PCE Index (monthly) from FRED
    print("Fetching US GDP and Core PCE inflation from FRED...")
    us_gdp = fetch_fred_series("GDPC1")
    core_pce_index = fetch_fred_series("PCEPILFE")

    # Convert Core PCE index to YoY inflation rate (%)
    core_pce_yoy = core_pce_index.pct_change(12) * 100

    # Combine macro series onto the weekly index using forward-fill (no lookahead bias)
    weekly_df["us_gdp"] = us_gdp.reindex(weekly_df.index, method="ffill")
    weekly_df["core_pce_rate"] = core_pce_yoy.reindex(weekly_df.index, method="ffill")

    weekly_df = weekly_df.dropna()
    weekly_df.index.name = "Date"

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    weekly_df.to_csv(save_path)
    return weekly_df


if __name__ == "__main__":
    out_file = "data/cleaned_data.csv"
    data = fetch_and_clean_data(save_path=out_file)

    print(f"Saved {len(data)} weekly rows to {out_file}")
    print(f"Date range: {data.index.min().date()} -> {data.index.max().date()}")
    print(f"Nulls left: {data.isna().sum().sum()}")
    print("\First 5 rows:")
    print(data.head().round(2))