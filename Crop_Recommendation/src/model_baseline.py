
from pathlib import Path

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "datasets" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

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
TEST_SIZE = 0.20
CV_FOLDS = 5


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset():

    csv_files = list(DATASET_DIR.glob("*.csv"))

    if len(csv_files) != 1:
        raise ValueError(
            f"Expected exactly one CSV file. Found: {len(csv_files)}"
        )

    df = pd.read_csv(csv_files[0])

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    return X, y


# --------------------------------------------------
# DEFINE BASELINE MODELS
# --------------------------------------------------

def create_models():

    models = {

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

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

    return models


# --------------------------------------------------
# CROSS VALIDATION
# --------------------------------------------------

def evaluate_cross_validation(models, X_train, y_train):

    print("\n" + "=" * 75)
    print("CROSS VALIDATION RESULTS")
    print("=" * 75)

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro"
    }

    results = []

    for name, model in models.items():

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        result = {
            "Model": name,
            "CV Accuracy Mean": scores["test_accuracy"].mean(),
            "CV Accuracy Std": scores["test_accuracy"].std(),
            "CV Precision Macro": scores["test_precision_macro"].mean(),
            "CV Recall Macro": scores["test_recall_macro"].mean(),
            "CV F1 Macro": scores["test_f1_macro"].mean()
        }

        results.append(result)

        print(f"\n{name}")
        print("-" * 45)

        for metric, value in result.items():
            if metric != "Model":
                print(f"{metric}: {value:.4f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "baseline_cv_results.csv",
        index=False
    )

    return results_df


# --------------------------------------------------
# HOLDOUT TEST EVALUATION
# --------------------------------------------------

def evaluate_test_set(models, X_train, X_test, y_train, y_test):

    print("\n" + "=" * 75)
    print("INDEPENDENT TEST SET RESULTS")
    print("=" * 75)

    results = []

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        results.append({
            "Model": name,
            "Test Accuracy": accuracy,
            "Test Precision Macro": precision,
            "Test Recall Macro": recall,
            "Test F1 Macro": f1
        })

        print(f"\n{name}")
        print("-" * 45)

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")

        # Per-class report
        report = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).transpose()

        report_df.to_csv(
            REPORT_DIR / f"{name.lower().replace(' ', '_')}_report.csv"
        )

        # Confusion matrix
        labels = sorted(y_test.unique())

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=labels
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=labels,
            columns=labels
        )

        matrix_df.to_csv(
            REPORT_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.csv"
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "baseline_test_results.csv",
        index=False
    )

    return results_df


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 75)
    print("SOILSURE - MODULE 2B: BASELINE MODEL COMPARISON")
    print("=" * 75)

    X, y = load_dataset()

    print(f"\nDataset observations: {len(X)}")
    print(f"Input features: {len(FEATURE_COLUMNS)}")
    print(f"Crop classes: {y.nunique()}")

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"\nTraining observations: {len(X_train)}")
    print(f"Testing observations: {len(X_test)}")

    # Model creation
    models = create_models()

    # Cross validation on training set
    cv_results = evaluate_cross_validation(
        models,
        X_train,
        y_train
    )

    # Independent holdout evaluation
    test_results = evaluate_test_set(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Combined comparison
    final_results = pd.merge(
        cv_results,
        test_results,
        on="Model"
    )

    final_results = final_results.sort_values(
        by="CV F1 Macro",
        ascending=False
    )

    final_results.to_csv(
        REPORT_DIR / "baseline_model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("FINAL BASELINE COMPARISON")
    print("=" * 75)

    print(final_results.round(4).to_string(index=False))

    print("\nReports saved in:", REPORT_DIR)

    print("\nBaseline evaluation completed.")


if __name__ == "__main__":
    main()
