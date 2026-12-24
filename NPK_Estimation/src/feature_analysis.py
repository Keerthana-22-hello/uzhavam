
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT_DIR / "dataset" / "soil_dataset.csv"
REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_COLUMNS = [
    "PH",
    "Temperature (℃)",
    "conductivity(us/cm)",
    "humidity(%)"
]

TARGET_COLUMNS = [
    "N(mg/kg)",
    "P(mg/kg)",
    "K(mg/kg)"
]

RANDOM_STATE = 42
TEST_SIZE = 0.20


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = INPUT_COLUMNS + TARGET_COLUMNS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    for col in required_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.replace([np.inf, -np.inf], np.nan)

    # Keep rows with valid target values.
    df = df.dropna(subset=TARGET_COLUMNS)

    print("Dataset loaded successfully")
    print("Rows:", len(df))
    print("Input features:", len(INPUT_COLUMNS))
    print("Target variables:", len(TARGET_COLUMNS))

    return df


# --------------------------------------------------
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

def chronological_split(df):

    if "Time" not in df.columns:
        raise ValueError(
            "Time column is required for chronological splitting."
        )

    df = df.copy()

    df["_parsed_time"] = pd.to_datetime(
        df["Time"], errors="coerce"
    )

    if df["_parsed_time"].isna().any():
        raise ValueError(
            "Some timestamps could not be parsed. "
            "Resolve timestamp issues before analysis."
        )

    df = df.sort_values("_parsed_time")

    split_index = int(len(df) * (1 - TEST_SIZE))

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    print("\nChronological split")
    print("Training rows:", len(train_df))
    print("Testing rows:", len(test_df))

    return train_df, test_df


# --------------------------------------------------
# 4. CORRELATION ANALYSIS
# --------------------------------------------------

def correlation_analysis(df):

    selected_columns = INPUT_COLUMNS + TARGET_COLUMNS

    data = df[selected_columns]

    pearson = data.corr(method="pearson")
    spearman = data.corr(method="spearman")

    pearson.to_csv(
        REPORT_DIR / "pearson_correlation.csv"
    )

    spearman.to_csv(
        REPORT_DIR / "spearman_correlation.csv"
    )

    # Pearson heatmap
    fig, ax = plt.subplots(figsize=(11, 8))

    image = ax.imshow(
        pearson,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(selected_columns)))
    ax.set_yticks(range(len(selected_columns)))

    ax.set_xticklabels(
        selected_columns, rotation=45, ha="right"
    )

    ax.set_yticklabels(selected_columns)

    for i in range(len(selected_columns)):
        for j in range(len(selected_columns)):
            ax.text(
                j, i,
                f"{pearson.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8
            )

    fig.colorbar(image, ax=ax)
    ax.set_title("Pearson Correlation Matrix")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "correlation_matrix.png",
        dpi=300
    )

    plt.close()

    print("\nCorrelation analysis completed")


# --------------------------------------------------
# 5. INDIVIDUAL TARGET FEATURE IMPORTANCE
# --------------------------------------------------

def feature_importance_analysis(train_df):

    X_train = train_df[INPUT_COLUMNS]

    results = []

    for target in TARGET_COLUMNS:

        print(f"\nAnalysing target: {target}")

        y_train = train_df[target]

        valid = y_train.notna()

        X = X_train.loc[valid]
        y = y_train.loc[valid]

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),

            ("model", ExtraTreesRegressor(
                n_estimators=300,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])

        pipeline.fit(X, y)

        model = pipeline.named_steps["model"]

        importance = model.feature_importances_

        for feature, score in zip(
            INPUT_COLUMNS, importance
        ):
            results.append({
                "Target": target,
                "Feature": feature,
                "Importance": score
            })

    importance_df = pd.DataFrame(results)

    importance_df.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    # Plot separately for each target
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    for ax, target in zip(axes, TARGET_COLUMNS):

        subset = importance_df[
            importance_df["Target"] == target
        ].sort_values("Importance")

        ax.barh(
            subset["Feature"],
            subset["Importance"]
        )

        ax.set_title(f"Importance: {target}")
        ax.set_xlabel("Importance")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "feature_importance.png",
        dpi=300
    )

    plt.close()

    print("\nFeature importance analysis completed")

    return importance_df


# --------------------------------------------------
# 6. DISTRIBUTION ANALYSIS
# --------------------------------------------------

def distribution_analysis(df):

    # Input feature distributions
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8)
    )

    for ax, column in zip(
        axes.flatten(), INPUT_COLUMNS
    ):
        ax.hist(
            df[column].dropna(),
            bins=30,
            edgecolor="black"
        )

        ax.set_title(column)
        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "feature_distribution.png",
        dpi=300
    )

    plt.close()

    # Target distributions
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    for ax, column in zip(
        axes, TARGET_COLUMNS
    ):
        ax.hist(
            df[column].dropna(),
            bins=30,
            edgecolor="black"
        )

        ax.set_title(column)
        ax.set_xlabel("Concentration (mg/kg)")
        ax.set_ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "target_distribution.png",
        dpi=300
    )

    plt.close()

    print("\nDistribution analysis completed")


# --------------------------------------------------
# 7. GENERATE SUMMARY REPORT
# --------------------------------------------------

def generate_summary(df, importance_df):

    summary = {
        "dataset_rows": int(len(df)),
        "input_features": INPUT_COLUMNS,
        "target_variables": TARGET_COLUMNS,
        "missing_values": {
            col: int(df[col].isna().sum())
            for col in INPUT_COLUMNS + TARGET_COLUMNS
        },
        "target_statistics": {},
        "feature_importance": {}
    }

    for target in TARGET_COLUMNS:

        summary["target_statistics"][target] = (
            df[target].describe().to_dict()
        )

        subset = importance_df[
            importance_df["Target"] == target
        ].sort_values(
            "Importance", ascending=False
        )

        summary["feature_importance"][target] = (
            subset.to_dict(orient="records")
        )

    with open(
        REPORT_DIR / "feature_analysis_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            default=float
        )

    print("\nSummary report generated")


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def run_feature_analysis():

    print("=" * 60)
    print("SOILSURE - NPK FEATURE ANALYSIS")
    print("=" * 60)

    df = load_dataset()

    train_df, test_df = chronological_split(df)

    correlation_analysis(df)

    importance_df = feature_importance_analysis(
        train_df
    )

    distribution_analysis(df)

    generate_summary(
        df,
        importance_df
    )

    print("\n" + "=" * 60)
    print("FEATURE ANALYSIS COMPLETED")
    print("Reports saved in:", REPORT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    run_feature_analysis()
