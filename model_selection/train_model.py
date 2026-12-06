import os
import sys

# fixing path error when running directly from vscode
project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.getcwd() != project_folder:
    os.chdir(project_folder)
if project_folder not in sys.path:
    sys.path.append(project_folder)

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
# from sklearn.ensemble import RandomForestRegressor   # tried earlier, doesn't give 10%/90% quantiles directly

from src.feature_engineering import make_features

quantile_list = [0.10, 0.50, 0.90]
csv_file_path = "data/cleaned_data.csv"
saved_model_path = "src/gold_production_pipeline.pkl"


def get_model(model_type, q_value):
    if model_type == "XGBoost":
        return XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q_value,
            n_estimators=200,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
    elif model_type == "LightGBM":
        return LGBMRegressor(
            objective="quantile",
            alpha=q_value,
            n_estimators=200,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
    elif model_type == "LinearQuantile":
        # LinearQuantile needs scaling otherwise solver complains
        linear_pipe = make_pipeline(
            StandardScaler(),
            QuantileRegressor(quantile=q_value, alpha=0.01, solver="highs"),
        )
        return linear_pipe
    else:
        raise ValueError("Model name not valid: " + str(model_type))

def check_model_score(model_type, x_data, y_data):
    splitter = TimeSeriesSplit(n_splits=5)

    rmse_list = []
    naive_rmse_list = []
    dir_acc_list = []

    fold_no = 1
    for train_idx, test_idx in splitter.split(x_data):
        x_train = x_data.iloc[train_idx]
        y_train = y_data.iloc[train_idx]
        x_test = x_data.iloc[test_idx]
        y_test = y_data.iloc[test_idx]

        temp_model = get_model(model_type, 0.50)
        temp_model.fit(x_train, y_train)
        pred_vals = temp_model.predict(x_test)

        fold_rmse = np.sqrt(mean_squared_error(y_test, pred_vals))
        rmse_list.append(fold_rmse)
        # print("fold", fold_no, "rmse:", round(fold_rmse, 5))

        # baseline = always predict 0 return
        zero_preds = np.zeros_like(y_test)
        naive_rmse = np.sqrt(mean_squared_error(y_test, zero_preds))
        naive_rmse_list.append(naive_rmse)

        same_sign = np.sign(pred_vals) == np.sign(y_test)
        dir_acc_list.append(np.mean(same_sign))
        fold_no = fold_no + 1

    avg_rmse = float(np.mean(rmse_list))
    avg_naive = float(np.mean(naive_rmse_list))
    theil_u = float(avg_rmse / avg_naive)
    avg_dir_acc = float(np.mean(dir_acc_list) * 100)

    return {
        "rmse": avg_rmse,
        "naive_rmse": avg_naive,
        "theils_u": theil_u,
        "dir_acc": avg_dir_acc,
    }


def train_everything(data_file=csv_file_path, model_file=saved_model_path):
    gold_df = pd.read_csv(data_file, index_col=0, parse_dates=True)
    feat_df = make_features(gold_df, add_target=True)

    input_x = feat_df.drop(columns=["target_next_wk_ret"])
    target_y = feat_df["target_next_wk_ret"]

    # STEP 1: compare all 3 models
    model_names = ["XGBoost", "LightGBM", "LinearQuantile"]
    all_scores = {}

    for name in model_names:
        print("Testing:", name)
        all_scores[name] = check_model_score(name, input_x, target_y)

    # step 2 - pick model with smallest rmse
    winner_name = ""
    smallest_rmse = 999999.0
    for name in model_names:
        if all_scores[name]["rmse"] < smallest_rmse:
            smallest_rmse = all_scores[name]["rmse"]
            winner_name = name

    # step 3: retrain winner on all rows for 10%, 50%, 90%
    final_models = {}
    for q_val in quantile_list:
        model_obj = get_model(winner_name, q_val)
        model_obj.fit(input_x, target_y)
        final_models[q_val] = model_obj

    saved_data = {
        "best_model_name": winner_name,
        "models": final_models,
        "features": list(input_x.columns),
        "metrics": all_scores[winner_name],
        "comparison": all_scores,
        "last_trained_date": datetime.now().isoformat(),
    }

    joblib.dump(saved_data, model_file)
    return saved_data


if __name__ == "__main__":
    output_info = train_everything()

    print("\n--- Walk-Forward Results ---")
    score_table = pd.DataFrame(output_info["comparison"]).T
    print(score_table.round(5))

    print("\nWinner:", output_info["best_model_name"])
    print("Saved to:", saved_model_path)
    print("Time:", output_info["last_trained_date"])
