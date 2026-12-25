
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "datasets" / "raw" / "Crop_Recommendation.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]
TARGET = "label"

X = df[FEATURES]
y = df[TARGET]

# Train final model on the complete dataset
model = ExtraTreesClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

# Save model
model_path = MODEL_DIR / "crop_recommendation_model.joblib"
joblib.dump(model, model_path, compress=3)

# Save metadata
metadata = {
    "model": "ExtraTreesClassifier",
    "n_estimators": 100,
    "random_state": 42,
    "features": FEATURES,
    "target": TARGET,
    "classes": sorted(y.unique().tolist()),
    "training_rows": len(df),
    "dataset": DATA_PATH.name
}

metadata_path = MODEL_DIR / "crop_recommendation_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

# Verify saved model
loaded_model = joblib.load(model_path)
sample_prediction = loaded_model.predict(X.iloc[[0]])

print("=" * 55)
print("CROP RECOMMENDATION MODEL EXPORTED")
print("=" * 55)
print(f"Algorithm       : Extra Trees Classifier")
print(f"Training rows   : {len(df)}")
print(f"Crop classes    : {len(model.classes_)}")
print(f"Model size      : {model_path.stat().st_size / (1024 * 1024):.2f} MB")
print(f"Model path      : {model_path}")
print(f"Metadata path   : {metadata_path}")
print(f"Test prediction : {sample_prediction[0]}")
print("=" * 55)
