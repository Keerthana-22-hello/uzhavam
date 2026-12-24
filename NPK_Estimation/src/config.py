from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset" / "soil_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

# Exact source-column names observed in the supplied CSV inspection.
SOURCE_FEATURE_COLUMNS = {
    "ph": "PH",
    "temperature_c": "Temperature (℃)",
    "ec_us_cm": "conductivity(us/cm)",
    # Provisional: confirm this is soil moisture, not atmospheric humidity.
    "moisture_input": "humidity(%)",
}

SOURCE_TARGET_COLUMNS = {
    "nitrogen_mg_kg": "N(mg/kg)",
    "phosphorus_mg_kg": "P(mg/kg)",
    "potassium_mg_kg": "K(mg/kg)",
}

FEATURE_NAMES = list(SOURCE_FEATURE_COLUMNS.keys())
TARGET_NAMES = list(SOURCE_TARGET_COLUMNS.keys())

RANDOM_STATE = 42
TEST_SIZE = 0.20
