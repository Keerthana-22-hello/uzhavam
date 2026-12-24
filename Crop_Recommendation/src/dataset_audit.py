
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "datasets" / "raw"

EXPECTED_COLUMNS = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
    "label",
]

FEATURE_COLUMNS = EXPECTED_COLUMNS[:-1]
TARGET_COLUMN = "label"


def load_dataset():
    csv_files = list(DATASET_DIR.glob("*.csv"))

    if len(csv_files) == 0:
        raise FileNotFoundError(
            f"No CSV file found in: {DATASET_DIR}"
        )

    if len(csv_files) > 1:
        raise ValueError(
            f"Multiple CSV files found: {csv_files}. "
            "Keep only the selected dataset in this folder."
        )

    file_path = csv_files[0]

    print(f"\nDataset file: {file_path.name}")

    df = pd.read_csv(file_path)

    return df


def audit_dataset(df):

    print("\n" + "=" * 65)
    print("SOILSURE - MODULE 2B: DATASET AUDIT")
    print("=" * 65)

    # 1. Basic information
    print("\n[1] DATASET DIMENSIONS")
    print("-" * 40)
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # 2. Column verification
    print("\n[2] COLUMN VALIDATION")
    print("-" * 40)

    print("Actual columns:", list(df.columns))

    missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)
    unexpected_columns = set(df.columns) - set(EXPECTED_COLUMNS)

    print("Missing columns:", missing_columns)
    print("Unexpected columns:", unexpected_columns)

    if missing_columns:
        raise ValueError("Required dataset columns are missing.")

    if unexpected_columns:
        print("WARNING: Unexpected columns require investigation.")

    # 3. Data types
    print("\n[3] DATA TYPES")
    print("-" * 40)
    print(df.dtypes)

    # 4. Missing values
    print("\n[4] MISSING VALUES")
    print("-" * 40)
    print(df.isnull().sum())

    # 5. Duplicate records
    print("\n[5] DUPLICATE RECORDS")
    print("-" * 40)
    print("Complete duplicate rows:", df.duplicated().sum())

    # 6. Numeric conversion validation
    print("\n[6] NUMERIC FEATURE VALIDATION")
    print("-" * 40)

    numeric_df = df[FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )

    invalid_numeric = numeric_df.isnull().sum()

    print("Invalid numeric values:")
    print(invalid_numeric)

    if invalid_numeric.sum() > 0:
        print("WARNING: Numeric conversion failures detected.")

    # 7. Statistical summary
    print("\n[7] FEATURE STATISTICS")
    print("-" * 40)

    print(numeric_df.describe().round(3).to_string())

    # 8. Crop distribution
    print("\n[8] CROP CLASS DISTRIBUTION")
    print("-" * 40)

    print(df[TARGET_COLUMN].value_counts().to_string())

    print("\nUnique crop classes:",
          df[TARGET_COLUMN].nunique())

    # 9. Feature-vector duplicates
    print("\n[9] DUPLICATE FEATURE VECTORS")
    print("-" * 40)

    print(
        numeric_df.duplicated().sum(),
        "duplicate feature vectors"
    )

    # 10. Invalid values
    print("\n[10] BASIC DOMAIN CHECKS")
    print("-" * 40)

    checks = {
        "Negative NPK values": (
            numeric_df[["N", "P", "K"]] < 0
        ).any(axis=1).sum(),

        "Temperature <= -273.15 C": (
            numeric_df["temperature"] <= -273.15
        ).sum(),

        "Humidity outside 0-100": (
            ~numeric_df["humidity"].between(0, 100)
        ).sum(),

        "pH outside 0-14": (
            ~numeric_df["ph"].between(0, 14)
        ).sum(),

        "Negative rainfall": (
            numeric_df["rainfall"] < 0
        ).sum(),
    }

    for check, count in checks.items():
        print(f"{check}: {count}")

    # 11. Final audit status
    print("\n" + "=" * 65)
    print("AUDIT SUMMARY")
    print("=" * 65)

    print(f"Total observations: {len(df)}")
    print(f"Total features: {len(FEATURE_COLUMNS)}")
    print(f"Target variable: {TARGET_COLUMN}")
    print(f"Crop categories: {df[TARGET_COLUMN].nunique()}")

    print("\nAudit execution completed.")
    print("No dataset modifications were performed.")

    return numeric_df


def main():

    df = load_dataset()
    audit_dataset(df)


if __name__ == "__main__":
    main()
