
from pathlib import Path
import joblib
import json
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "soil_dataset.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

FEATURES = [
    "PH",
    "Temperature (℃)",
    "conductivity(us/cm)",
    "humidity(%)"
]

TARGETS = [
    "N(mg/kg)",
    "P(mg/kg)",
    "K(mg/kg)"
]

X = df[FEATURES]
y = df[TARGETS]

# Split for evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Compact Extra Trees model
model = ExtraTreesRegressor(
    n_estimators=30,
    max_depth=12,
    min_samples_leaf=2,
    max_features=1.0,
    random_state=42,
    n_jobs=-1
)

# Initial training and evaluation
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n========== MODEL EVALUATION ==========")

for i, target in enumerate(TARGETS):
    actual = y_test.iloc[:, i]
    predicted = predictions[:, i]

    print(f"\n{target}")
    print(f"R2   : {r2_score(actual, predicted):.4f}")
    print(f"MAE  : {mean_absolute_error(actual, predicted):.4f}")
    print(f"RMSE : {mean_squared_error(actual, predicted) ** 0.5:.4f}")

# Retrain selected configuration on complete dataset
final_model = ExtraTreesRegressor(
    n_estimators=30,
    max_depth=12,
    min_samples_leaf=2,
    max_features=1.0,
    random_state=42,
    n_jobs=-1
)

final_model.fit(X, y)

# Export
model_path = MODEL_DIR / "npk_compact_model.joblib"

joblib.dump(final_model, model_path, compress=3)

metadata = {
    "algorithm": "ExtraTreesRegressor",
    "n_estimators": 30,
    "max_depth": 12,
    "min_samples_leaf": 2,
    "features": FEATURES,
    "targets": TARGETS,
    "training_rows": len(df)
}

with open(MODEL_DIR / "npk_model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

# Verify loading and prediction
loaded_model = joblib.load(model_path)
sample = loaded_model.predict(X.iloc[[0]])

print("\n========== MODEL EXPORTED ==========")
print("Model:", model_path.name)
print(f"Size: {model_path.stat().st_size / (1024 * 1024):.2f} MB")
print("Sample NPK prediction:", sample[0])
print("Export and verification successful.")
