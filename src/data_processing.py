import os
import pandas as pd
import yfinance as yf

# ===== Yahoo Finance Tickers =====
ticker_dict = {
    "gold": "GC=F",
    "dxy": "DX-Y.NYB",
    "yield_10y": "^TNX",
    "vix": "^VIX",
    "silver": "SI=F",
    "usdinr": "USDINR=X",
}

# old_start = "2010-01-01"   # tried 2010 first, changed to 2005 for more training rows


def download_fred_data(series_name):
    fred_url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + series_name
    fred_df = pd.read_csv(fred_url, index_col=0, parse_dates=True, na_values=".")
    # print(fred_df.tail(3))
    clean_col = fred_df.iloc[:, 0].dropna()
    return clean_col


def get_and_save_data(start_day="2005-01-01", output_file="data/cleaned_data.csv"):
    print(f"Downloading market data from {start_day}...")

    ticker_codes = list(ticker_dict.values())
    downloaded_data = yf.download(ticker_codes, start=start_day, auto_adjust=True, progress=False)
    # print("raw shape:", downloaded_data.shape)

    if isinstance(downloaded_data.columns, pd.MultiIndex):
        price_df = downloaded_data["Close"].copy()
    else:
        price_df = downloaded_data.copy()

    # renaming columns manually so i don't get confused later
    price_df = price_df.rename(columns={
        "GC=F": "gold",
        "DX-Y.NYB": "dxy",
        "^TNX": "yield_10y",
        "^VIX": "vix",
        "SI=F": "silver",
        "USDINR=X": "usdinr",
    })

    price_df = price_df[["gold", "dxy", "yield_10y", "vix", "silver", "usdinr"]]

    # convert daily to weekly friday close (fill holidays)
    weekly_data = price_df.resample("W-FRI").last().ffill()


    # ===== Macro Data from FRED =====
    print("Getting GDP and Core PCE from FRED...")
    gdp_data = download_fred_data("GDPC1")
    pce_index_data = download_fred_data("PCEPILFE")

    pce_yearly_pct = pce_index_data.pct_change(12) * 100

    # forward fill macro values onto friday dates
    weekly_data["us_gdp"] = gdp_data.reindex(weekly_data.index, method="ffill")
    weekly_data["core_pce_rate"] = pce_yearly_pct.reindex(weekly_data.index, method="ffill")

    weekly_data = weekly_data.dropna()
    weekly_data.index.name = "Date"

    folder_path = os.path.dirname(output_file)
    if folder_path:
        os.makedirs(folder_path, exist_ok=True)

    weekly_data.to_csv(output_file)
    return weekly_data


if __name__ == "__main__":
    csv_path = "data/cleaned_data.csv"
    final_data = get_and_save_data(output_file=csv_path)

    print("Saved", len(final_data), "rows to", csv_path)
    print("Dates:", final_data.index.min().date(), "to", final_data.index.max().date())
    print("Nulls:", final_data.isna().sum().sum())
    print(final_data.head().round(2))
    # print(final_data.tail().round(2))
