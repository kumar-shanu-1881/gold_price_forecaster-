
import os
import joblib
import numpy as np
import pandas as pd


from datetime import datetime
from src.data_processing import fetch_and_clean_data
from src.feature_engineering import create_features
from model_selection.train_model import train_and_save

DATA_PATH = "data/cleaned_data.csv"
MODEL_PATH = "src/gold_production_pipeline.pkl"
TROY_OZ_TO_10G = 10.0 / 31.1035
MAX_MODEL_AGE_DAYS = 30

def load_data(data_path=DATA_PATH):
    return pd.read_csv(data_path, index_col=0, parse_dates=True)


def load_artifact(model_path=MODEL_PATH):
    return joblib.load(model_path)


def get_weekly_forecast(overrides=None, data_path=DATA_PATH, model_path=MODEL_PATH):
    df = load_data(data_path)
    artifact = load_artifact(model_path)

    # Apply manual What-If values to the latest week if provided
    df_sim = df.copy()
    if overrides:
        latest_idx = df_sim.index[-1]
        for col, val in overrides.items():
            if col in df_sim.columns:
                df_sim.loc[latest_idx, col] = val

    feat = create_features(df_sim, include_target=False)
    latest_X = feat[artifact["features"]].iloc[[-1]]

    last_usd = float(df_sim["gold"].iloc[-1])
    usdinr = float(df_sim["usdinr"].iloc[-1])

    preds = {}
    for q, label in [(0.10, "low"), (0.50, "median"), (0.90, "high")]:
        pred_ret = float(artifact["models"][q].predict(latest_X)[0])
        price_usd = last_usd * np.exp(pred_ret)
        preds[label] = {
            "usd_oz": round(price_usd, 2),
            "inr_10g": round(price_usd * TROY_OZ_TO_10G * usdinr, 2),
        }

    return {
        "df": df_sim,
        "as_of_date": df_sim.index[-1].strftime("%Y-%m-%d"),
        "current_usd_oz": round(last_usd, 2),
        "current_inr_10g": round(last_usd * TROY_OZ_TO_10G * usdinr, 2),
        "forecast": preds,
        "best_model": artifact["best_model_name"],
        "metrics": artifact["metrics"],
        "comparison": artifact["comparison"],
        "last_trained_date": artifact["last_trained_date"],
    }

def get_model_status(model_path=MODEL_PATH, max_age_days=MAX_MODEL_AGE_DAYS):
    if not os.path.exists(model_path):
        return {
            "exists": False,
            "last_trained": None,
            "age_days": None,
            "days_left": 0,
            "is_stale": True,
        }

    artifact = load_artifact(model_path)
    last_trained = datetime.fromisoformat(artifact["last_trained_date"])
    age_days = (datetime.now() - last_trained).days
    days_left = max(0, max_age_days - age_days)

    return {
        "exists": True,
        "last_trained": last_trained.strftime("%Y-%m-%d"),
        "age_days": age_days,
        "days_left": days_left,
        "is_stale": age_days >= max_age_days,
    }


def retrain_pipeline():
    fetch_and_clean_data(save_path=DATA_PATH)
    return train_and_save(data_path=DATA_PATH, model_path=MODEL_PATH)


def check_and_retrain_if_stale(max_age_days=MAX_MODEL_AGE_DAYS):
    status = get_model_status(max_age_days=max_age_days)
    if status["is_stale"]:
        retrain_pipeline()
        return True
    return False