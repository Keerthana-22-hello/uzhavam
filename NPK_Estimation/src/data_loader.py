import pandas as pd

from src.config import (
    DATASET_PATH,
    SOURCE_FEATURE_COLUMNS,
    SOURCE_TARGET_COLUMNS,
)


def load_dataset(csv_path=DATASET_PATH):
    #"\"\"Load the CSV and return canonical feature/target dataframes.\"\"\"
    csv_path = str(csv_path)
    try:
        raw = pd.read_csv(csv_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}. Put soil_dataset.csv in dataset/."
        ) from exc

    required_source_columns = (
        list(SOURCE_FEATURE_COLUMNS.values())
        + list(SOURCE_TARGET_COLUMNS.values())
    )
    missing_columns = [c for c in required_source_columns if c not in raw.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: "
            + ", ".join(missing_columns)
            + f"\nAvailable columns: {raw.columns.tolist()}"
        )

    selected = raw[required_source_columns].copy()
    selected = selected.rename(
        columns={
            **{v: k for k, v in SOURCE_FEATURE_COLUMNS.items()},
            **{v: k for k, v in SOURCE_TARGET_COLUMNS.items()},
        }
    )

    # Convert values to numeric. Unparseable entries become NaN and are
    # handled by the preprocessing pipeline; infinities are also invalid.
    for column in selected.columns:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    selected = selected.replace([float("inf"), float("-inf")], pd.NA)

    X = selected[list(SOURCE_FEATURE_COLUMNS.keys())]
    y = selected[list(SOURCE_TARGET_COLUMNS.keys())]

    print(f"Loaded CSV: {csv_path}")
    print(f"Original rows: {len(raw)}")
    print(f"Selected model columns: {len(required_source_columns)}")
    print(f"Feature shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    if "humidity(%)" in raw.columns:
        print(
            "WARNING: 'humidity(%)' is mapped to moisture_input provisionally. "
            "Verify that it is soil moisture, not atmospheric relative humidity."
        )

    return X, y, raw
