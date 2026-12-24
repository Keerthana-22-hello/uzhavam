import json
import joblib
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline

from src.config import MODEL_DIR, REPORT_DIR, FEATURE_NAMES, TARGET_NAMES
from src.data_loader import load_dataset
from src.preprocessing import chronological_split, make_feature_imputer
from src.evaluate import calculate_metrics, aggregate_rmse


def build_candidates():
    return {
        "decision_tree": DecisionTreeRegressor(
            random_state=42, min_samples_leaf=2
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=300,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
    }


def train_and_compare(csv_path=None):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if csv_path is None:
        X, y, raw = load_dataset()
    else:
        X, y, raw = load_dataset(csv_path)

    # Remove rows with missing target values. Feature missing values are
    # imputed inside each training pipeline without looking at the test set.
    valid_targets = y.notna().all(axis=1)
    X = X.loc[valid_targets]
    y = y.loc[valid_targets]
    raw_for_split = raw.loc[valid_targets]

    if len(X) < 20:
        raise ValueError(
            f"Only {len(X)} usable rows remain. At least 20 are required."
        )

    X_train, X_test, y_train, y_test = chronological_split(
        X, y, raw_for_split
    )

    results = {}
    summary = []

    for name, estimator in build_candidates().items():
        pipeline = Pipeline([
            ("imputer", make_feature_imputer()),
            ("regressor", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        metrics = calculate_metrics(y_test, predictions)
        score = aggregate_rmse(metrics)

        results[name] = {
            "pipeline": pipeline,
            "metrics": metrics,
            "aggregate_rmse": score,
        }
        metrics.to_csv(REPORT_DIR / f"{name}_metrics.csv", index=False)
        summary.append({
            "model": name,
            "mean_RMSE": score,
            "mean_MAE": float(metrics["MAE"].mean()),
            "mean_R2": float(metrics["R2"].mean()),
        })

        print(f"\n===== {name.upper()} =====")
        print(metrics.to_string(index=False))
        print(f"Mean RMSE across N, P, K: {score:.4f}")

    summary = sorted(summary, key=lambda row: row["mean_RMSE"])
    best_name = summary[0]["model"]
    best_pipeline = results[best_name]["pipeline"]

    model_path = MODEL_DIR / "best_npk_model.joblib"
    joblib.dump({
        "model": best_pipeline,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "target_names": TARGET_NAMES,
        "input_note": (
            "moisture_input currently maps to source humidity(%); "
            "verify physical meaning before field use."
        ),
    }, model_path)

    with open(REPORT_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n===== MODEL COMPARISON =====")
    for item in summary:
        print(item)
    print(f"\nBest baseline model: {best_name}")
    print(f"Saved model: {model_path}")

    return summary


if __name__ == "__main__":
    train_and_compare()
