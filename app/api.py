import os
from datetime import datetime
import joblib
import numpy as np
import pandas as pd

from src.data_processing import get_and_save_data
from src.feature_engineering import make_features
from model_selection.train_model import train_everything

csv_file_path = "data/cleaned_data.csv"
model_file_path = "src/gold_production_pipeline.pkl"
oz_to_10g = 10.0 / 31.1035  # 1 troy oz = 31.1035 grams
max_days_old = 30

# TODO: maybe add st.cache_data later if app becomes slow


def read_gold_csv(file_path=csv_file_path):
    return pd.read_csv(file_path, index_col=0, parse_dates=True)


def read_saved_model():
    return joblib.load(model_file_path)


def predict_next_week(custom_values=None):
    gold_df = read_gold_csv()
    saved_data = read_saved_model()

    # change last row only if user typed custom numbers in What-If tab
    working_df = gold_df.copy()
    if custom_values is not None:
        last_date = working_df.index[-1]
        for col_name in custom_values:
            if col_name in working_df.columns:
                working_df.loc[last_date, col_name] = custom_values[col_name]

    all_features_df = make_features(working_df, add_target=False)
    model_cols = saved_data["features"]
    latest_row = all_features_df[model_cols].iloc[[-1]]
    # print("latest_row date:", latest_row.index[-1])

    last_gold_usd = float(working_df["gold"].iloc[-1])
    last_usdinr = float(working_df["usdinr"].iloc[-1])
    current_inr_price = last_gold_usd * oz_to_10g * last_usdinr

    model_dict = saved_data["models"]

    # 10% low forecast
    low_ret = float(model_dict[0.10].predict(latest_row)[0])
    low_usd = last_gold_usd * np.exp(low_ret)
    low_inr = low_usd * oz_to_10g * last_usdinr

    # 50% median forecast
    median_ret = float(model_dict[0.50].predict(latest_row)[0])
    median_usd = last_gold_usd * np.exp(median_ret)
    median_inr = median_usd * oz_to_10g * last_usdinr

    # 90% high forecast
    high_ret = float(model_dict[0.90].predict(latest_row)[0])
    high_usd = last_gold_usd * np.exp(high_ret)
    high_inr = high_usd * oz_to_10g * last_usdinr

    forecast_dict = {
        "low": {"usd_oz": round(low_usd, 2), "inr_10g": round(low_inr, 2)},
        "median": {"usd_oz": round(median_usd, 2), "inr_10g": round(median_inr, 2)},
        "high": {"usd_oz": round(high_usd, 2), "inr_10g": round(high_inr, 2)},
    }
    # print("DEBUG forecast:", forecast_dict)

    return {
        "df": working_df,
        "as_of_date": working_df.index[-1].strftime("%Y-%m-%d"),
        "current_usd_oz": round(last_gold_usd, 2),
        "current_inr_10g": round(current_inr_price, 2),
        "forecast": forecast_dict,
        "best_model": saved_data["best_model_name"],
        "metrics": saved_data["metrics"],
        "comparison": saved_data["comparison"],
        "last_trained_date": saved_data["last_trained_date"],
    }


def check_model_info(limit_days=max_days_old):
    if not os.path.exists(model_file_path):
        return {
            "exists": False,
            "last_trained": None,
            "age_days": None,
            "days_left": 0,
            "is_stale": True,
        }

    saved_data = read_saved_model()
    trained_dt = datetime.fromisoformat(saved_data["last_trained_date"])
    age_in_days = (datetime.now() - trained_dt).days

    days_remaining = limit_days - age_in_days
    if days_remaining < 0:
        days_remaining = 0

    need_retrain = False
    if age_in_days >= limit_days:
        need_retrain = True

    return {
        "exists": True,
        "last_trained": trained_dt.strftime("%Y-%m-%d"),
        "age_days": age_in_days,
        "days_left": days_remaining,
        "is_stale": need_retrain,
    }


def run_retrain():
    get_and_save_data(output_file=csv_file_path)
    return train_everything(data_file=csv_file_path, model_file=model_file_path)

def retrain_if_needed(limit_days=max_days_old):
    info = check_model_info(limit_days=limit_days)
    if info["is_stale"] == True:
        run_retrain()
        return True
    return False
