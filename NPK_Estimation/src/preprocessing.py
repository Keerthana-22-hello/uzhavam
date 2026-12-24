import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TEST_SIZE


def chronological_split(X, y, raw, test_size=TEST_SIZE):
    '''"\"\"Hold out the latest observations by timestamp where possible.

    This is a practical baseline split. It does not guarantee independent
    soil-site validation if the same soil/site appears throughout the timeline.
    \"\"\"'''
    if "Time" not in raw.columns:
        print("WARNING: Time column unavailable; using a random split.")
        return train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_STATE
        )

    timestamps = pd.to_datetime(raw["Time"], errors="coerce")
    valid = timestamps.notna()

    if valid.sum() != len(raw):
        print("WARNING: Some timestamps are invalid; using a random split.")
        return train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_STATE
        )

    order = timestamps.sort_values(kind="stable").index
    split_index = int(len(order) * (1 - test_size))
    train_idx = order[:split_index]
    test_idx = order[split_index:]

    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Not enough rows for the requested train/test split.")

    print(
        "Using chronological holdout: earlier observations for training, "
        "latest observations for testing."
    )
    return (
        X.loc[train_idx],
        X.loc[test_idx],
        y.loc[train_idx],
        y.loc[test_idx],
    )


def make_feature_imputer():
   # \"\"\"Median imputation; tree models do not require feature scaling.\"\"\"
    return SimpleImputer(strategy="median")
