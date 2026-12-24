
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "datasets" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"

FEATURE_COLUMNS = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

TARGET_COLUMN = "label"

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset():

    csv_files = list(DATASET_DIR.glob("*.csv"))

    if len(csv_files) != 1:
        raise ValueError("Expected exactly one CSV file.")

    df = pd.read_csv(csv_files[0])

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    return X, y


# --------------------------------------------------
# CREATE MODELS
# --------------------------------------------------

def create_models():

    return {

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    }


# --------------------------------------------------
# FEATURE IMPORTANCE ANALYSIS
# --------------------------------------------------

def analyze_feature_importance():

    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    models = create_models()

    for name, model in models.items():

        print("\n" + "=" * 65)
        print(f"{name.upper()} - FEATURE IMPORTANCE")
        print("=" * 65)

        # Train model
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        baseline_f1 = f1_score(
            y_test,
            predictions,
            average="macro"
        )

        print(f"\nBaseline Test Macro F1: {baseline_f1:.4f}")

        # ------------------------------------------
        # 1. IMPURITY-BASED IMPORTANCE
        # ------------------------------------------

        impurity_importance = pd.DataFrame({

            "Feature": FEATURE_COLUMNS,

            "Impurity Importance":
                model.feature_importances_

        })

        impurity_importance = impurity_importance.sort_values(
            by="Impurity Importance",
            ascending=False
        )

        print("\nImpurity-Based Importance:")
        print(impurity_importance.to_string(index=False))

        # ------------------------------------------
        # 2. PERMUTATION IMPORTANCE
        # ------------------------------------------

        permutation = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="f1_macro",
            n_repeats=20,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        permutation_df = pd.DataFrame({

            "Feature": FEATURE_COLUMNS,

            "Permutation Mean":
                permutation.importances_mean,

            "Permutation Std":
                permutation.importances_std

        })

        permutation_df = permutation_df.sort_values(
            by="Permutation Mean",
            ascending=False
        )

        print("\nPermutation Importance:")
        print(permutation_df.to_string(index=False))

        # ------------------------------------------
        # 3. SAVE REPORTS
        # ------------------------------------------

        prefix = name.lower().replace(" ", "_")

        impurity_importance.to_csv(
            REPORT_DIR / f"{prefix}_impurity_importance.csv",
            index=False
        )

        permutation_df.to_csv(
            REPORT_DIR / f"{prefix}_permutation_importance.csv",
            index=False
        )

        # ------------------------------------------
        # 4. COMBINED REPORT
        # ------------------------------------------

        combined = pd.merge(
            impurity_importance,
            permutation_df,
            on="Feature"
        )

        combined.to_csv(
            REPORT_DIR / f"{prefix}_feature_analysis.csv",
            index=False
        )

    print("\nFeature importance analysis completed.")
    print("Reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    analyze_feature_importance()
