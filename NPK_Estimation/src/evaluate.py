import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import TARGET_NAMES


def calculate_metrics(y_true, y_pred):
    rows = []
    for index, target in enumerate(TARGET_NAMES):
        actual = np.asarray(y_true)[:, index]
        predicted = np.asarray(y_pred)[:, index]
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        rows.append({
            "target": target,
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": rmse,
            "R2": r2_score(actual, predicted),
        })
    return pd.DataFrame(rows)


def aggregate_rmse(metrics):
    #\"\"\"Unweighted mean of the three target RMSE values; useful for ranking.\"\"\"
    return float(metrics["RMSE"].mean())
