# SoilSure – Module 2A: NPK Prediction

Independent Python/scikit-learn project for predicting soil Nitrogen (N),
Phosphorus (P), and Potassium (K) from four input variables.

## Expected dataset

Place your CSV at:

`dataset/soil_dataset.csv`

Expected source columns (as observed in the supplied inspection output):

- `PH`
- `Temperature (℃)`
- `conductivity(us/cm)`
- `humidity(%)`  **provisional proxy; verify whether this is soil moisture**
- `N(mg/kg)`
- `P(mg/kg)`
- `K(mg/kg)`

The code maps these to the internal names `ph`, `temperature_c`,
`ec_us_cm`, `moisture_input`, `nitrogen_mg_kg`, `phosphorus_mg_kg`,
and `potassium_mg_kg`.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

This loads and validates the data, uses a chronological holdout split,
compares Decision Tree, Random Forest and Extra Trees regressors, reports
MAE/RMSE/R² for each nutrient, and saves the best model under `models/`.

## Predict with a saved model

```bash
python -m src.predict --ph 6.5 --temperature 27 --ec 450 --moisture 35
```

The `--moisture` argument currently represents the dataset's `humidity(%)`
column. Do not interpret predictions as soil-moisture-based predictions
until that column is confirmed to be soil moisture rather than atmospheric
relative humidity.

## Important limitations

- The dataset has 10,429 rows in the CSV, not the advertised 10,584.
- `humidity(%)` has not yet been verified as soil moisture.
- The NPK measurement/reference method has not yet been verified.
- Rows may be repeated readings from the same soil/site. A chronological
  holdout is used as a practical baseline, but it does not guarantee
  independent-site validation.
- The model's performance only measures agreement with the dataset's NPK
  targets. It does not establish laboratory accuracy or field reliability.

Do not use `Fertility(mg/kg)`, `SQI`, `SQI_Class`, `PH_Class`, or
`Soil_Condition` as model inputs. They may be derived from the target or
other soil measurements and could cause data leakage.

No rows are silently fabricated, and no outlier clipping or duplicate
deletion is performed automatically.
