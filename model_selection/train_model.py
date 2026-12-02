import os

os.chdir(r"C:\Users\bnsah\OneDrive\文档\PROJECTS(FINAL)\gold_price_forcast")

print(os.getcwd())

from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from src.feature_engineering import create_features


QUANTILES = [0.10, 0.50, 0.90]
DATA_PATH = "data/cleaned_data.csv"
MODEL_PATH = "src/gold_production_pipeline.pkl"


def build_model(model_name, alpha):
    if model_name == "XGBoost":
        return XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            n_estimators=200,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
    elif model_name == "LightGBM":
        return LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=200,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
    elif model_name == "LinearQuantile":
        return make_pipeline(
            StandardScaler(),
            QuantileRegressor(quantile=alpha, alpha=0.01, solver="highs"),
        )
    raise ValueError(f"Unknown model: {model_name}")




def evaluate_model(model_name, X, y):
    tscv = TimeSeriesSplit(n_splits=5)
    rmses, naive_rmses, dir_accs = [], [], []

    for train_idx, test_idx in tscv.split(X):
        model = build_model(model_name, alpha=0.50)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model.predict(X.iloc[test_idx])

        actual = y.iloc[test_idx]
        rmses.append(np.sqrt(mean_squared_error(actual, preds)))
        naive_rmses.append(np.sqrt(mean_squared_error(actual, np.zeros_like(actual))))
        dir_accs.append(np.mean(np.sign(preds) == np.sign(actual)))

    mean_rmse = float(np.mean(rmses))
    mean_naive = float(np.mean(naive_rmses))

    return {
        "rmse": mean_rmse,
        "naive_rmse": mean_naive,
        "theils_u": float(mean_rmse / mean_naive),
        "dir_acc": float(np.mean(dir_accs) * 100),
    }




def train_and_save(data_path=DATA_PATH, model_path=MODEL_PATH):
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    feat = create_features(df, include_target=True)

    X = feat.drop(columns=["target_next_wk_ret"])
    y = feat["target_next_wk_ret"]

    # 1. Benchmark all 3 candidate models
    candidates = ["XGBoost", "LightGBM", "LinearQuantile"]
    comparison = {}
    for name in candidates:
        comparison[name] = evaluate_model(name, X, y)

    # 2. Pick the model with the lowest walk-forward RMSE
    best_name = min(comparison, key=lambda name: comparison[name]["rmse"])

    # 3. Train final 10%, 50%, and 90% quantile models using the winner
    models = {}
    for q in QUANTILES:
        m = build_model(best_name, alpha=q)
        m.fit(X, y)
        models[q] = m

    artifact = {
        "best_model_name": best_name,
        "models": models,
        "features": list(X.columns),
        "metrics": comparison[best_name],
        "comparison": comparison,
        "last_trained_date": datetime.now().isoformat(),
    }

    joblib.dump(artifact, model_path)
    return artifact




if __name__ == "__main__":
    result = train_and_save()

    print("\n--- Walk-Forward Model Comparison ---")
    comp_df = pd.DataFrame(result["comparison"]).T
    print(comp_df.round(5))

    print(f"\nSelected Best Model: {result['best_model_name']}")
    print(f"Saved pipeline to:   {MODEL_PATH}")
    print(f"Last trained:        {result['last_trained_date']}")