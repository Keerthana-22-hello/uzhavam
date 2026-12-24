import argparse
import joblib
import pandas as pd

from src.config import MODEL_DIR, FEATURE_NAMES, TARGET_NAMES


def predict_npk(ph, temperature, ec, moisture, model_path=None):
    if model_path is None:
        model_path = MODEL_DIR / "best_npk_model.joblib"

    bundle = joblib.load(model_path)
    model = bundle["model"]

    sample = pd.DataFrame([{
        "ph": ph,
        "temperature_c": temperature,
        "ec_us_cm": ec,
        "moisture_input": moisture,
    }], columns=FEATURE_NAMES)

    prediction = model.predict(sample)[0]
    result = dict(zip(TARGET_NAMES, prediction))
    return result


def main():
    parser = argparse.ArgumentParser(description="SoilSure NPK prediction")
    parser.add_argument("--ph", type=float, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--ec", type=float, required=True)
    parser.add_argument(
        "--moisture", type=float, required=True,
        help="Currently maps to dataset humidity(%) column; verify its meaning."
    )
    args = parser.parse_args()

    result = predict_npk(
        args.ph, args.temperature, args.ec, args.moisture
    )
    print("\nPredicted NPK (dataset target units: mg/kg):")
    for nutrient, value in result.items():
        print(f"{nutrient}: {value:.3f}")


if __name__ == "__main__":
    main()
