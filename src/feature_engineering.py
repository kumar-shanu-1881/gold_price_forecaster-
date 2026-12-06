import numpy as np
import pandas as pd


def make_features(price_df, add_target=True):
    log_returns = np.log(price_df / price_df.shift(1))
    features_df = pd.DataFrame(index=price_df.index)

    # momentum returns for 1w, 4w, 12w
    market_cols = ["gold", "dxy", "yield_10y", "vix"]
    for col_name in market_cols:
        features_df[col_name + "_ret_1w"] = log_returns[col_name]
        features_df[col_name + "_ret_4w"] = log_returns[col_name].rolling(4).sum()
        features_df[col_name + "_ret_12w"] = log_returns[col_name].rolling(12).sum()

    # tried adding silver returns too earlier, skipped it because gold_silver_ratio worked better
    # features_df["silver_ret_1w"] = log_returns["silver"]

    features_df["gold_vol_4w"] = log_returns["gold"].rolling(4).std()     # 1 month volatility
    features_df["gold_vol_12w"] = log_returns["gold"].rolling(12).std()   # 3 month volatility
    features_df["gold_silver_ratio"] = price_df["gold"] / price_df["silver"]


    # macro columns
    features_df["us_gdp_yoy"] = price_df["us_gdp"].pct_change(52) * 100
    features_df["core_pce_rate"] = price_df["core_pce_rate"]
    features_df["core_pce_change_12w"] = price_df["core_pce_rate"] - price_df["core_pce_rate"].shift(12)

    # seasonality encoding (found this trick online for week numbers)
    week_num = price_df.index.isocalendar().week.astype(int)
    angle = 2 * np.pi * week_num / 52
    features_df["week_sin"] = np.sin(angle)
    features_df["week_cos"] = np.cos(angle)


    if add_target == True:
        features_df["target_next_wk_ret"] = log_returns["gold"].shift(-1)  # shift -1 = next week

    clean_features_df = features_df.dropna()
    return clean_features_df


if __name__ == "__main__":
    raw_df = pd.read_csv("data/cleaned_data.csv", index_col=0, parse_dates=True)
    result_df = make_features(raw_df, add_target=True)
    print("shape:", result_df.shape)
    print("null count:", result_df.isna().sum().sum())
    print(list(result_df.columns))
    # print(result_df.head(3))
