import numpy as np
import pandas as pd


def create_features(df, include_target=True):
    returns = np.log(df / df.shift(1))
    feat = pd.DataFrame(index=df.index)


    # Short, medium, and quarterly momentum for market indicators
    for col in ["gold", "dxy", "yield_10y", "vix"]:
        feat[f"{col}_ret_1w"] = returns[col]
        feat[f"{col}_ret_4w"] = returns[col].rolling(4).sum()
        feat[f"{col}_ret_12w"] = returns[col].rolling(12).sum()

    # Gold volatility and silver ratio
    feat["gold_vol_4w"] = returns["gold"].rolling(4).std()
    feat["gold_vol_12w"] = returns["gold"].rolling(12).std()
    feat["gold_silver_ratio"] = df["gold"] / df["silver"]


    # Macro fundamentals from FRED
    feat["us_gdp_yoy"] = df["us_gdp"].pct_change(52) * 100
    feat["core_pce_rate"] = df["core_pce_rate"]
    feat["core_pce_change_12w"] = df["core_pce_rate"] - df["core_pce_rate"].shift(12)



    # Seasonal week-of-year encoding
    week_num = df.index.isocalendar().week.astype(int)
    feat["week_sin"] = np.sin(2 * np.pi * week_num / 52)
    feat["week_cos"] = np.cos(2 * np.pi * week_num / 52)



    # Target: next week's gold log return (shifted so there's no data leakage)
    if include_target:
        feat["target_next_wk_ret"] = returns["gold"].shift(-1)

    return feat.dropna()




if __name__ == "__main__":
    data = pd.read_csv("data/cleaned_data.csv", index_col=0, parse_dates=True)
    features = create_features(data, include_target=True)

    print(f"Feature matrix shape: {features.shape}")
    print(f"Nulls left: {features.isna().sum().sum()}")
    print("\nColumns:")
    print(list(features.columns))