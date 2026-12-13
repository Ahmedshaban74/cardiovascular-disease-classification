import json
import math
import sys
from pathlib import Path
import joblib
import keras
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
import Config

model = keras.models.load_model(Config.MODELS_DIR / "paper_model.keras", compile=False)
scaler = joblib.load(Config.APP_DIR / "artifacts" / "scaler.joblib")

with open(Config.APP_DIR / "artifacts" / "features", "r", encoding="utf-8") as f:
    feature_config = json.load(f)

FEATURE_COLS = feature_config["features"]
SCALED_COLS = feature_config["scaled_features"]

NUMERIC_BOUNDS = {
    "age": (1, 120),
    "height": (50, 250),
    "weight": (30, 300),
    "ap_hi": (40, 340),
    "ap_lo": (20, 200),
}

CATEGORICAL_VALUES = {
    "gender": {0, 1},
    "cholesterol": {1, 2, 3},
    "gluc": {1, 2, 3},
    "smoke": {0, 1},
    "alco": {0, 1},
    "active": {0, 1},
}


def validate_input(form_input: dict) -> dict:
    missing = [col for col in FEATURE_COLS if col not in form_input]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")

    cleaned = {}
    for col in FEATURE_COLS:
        val = form_input[col]
        if val is None or (isinstance(val, bool) and col not in {"smoke", "alco", "active"}):
            raise ValueError(f"Invalid value for '{col}': {val}")

        num = float(val)
        if not math.isfinite(num):
            raise ValueError(f"'{col}' must be a finite number.")

        if col in NUMERIC_BOUNDS:
            low, high = NUMERIC_BOUNDS[col]
            if not (low <= num <= high):
                raise ValueError(f"'{col}' must be between {low} and {high}.")
            cleaned[col] = num
        else:
            allowed = CATEGORICAL_VALUES[col]
            if num not in allowed:
                raise ValueError(f"'{col}' must be one of {sorted(allowed)}.")
            cleaned[col] = int(num)

    if cleaned["ap_hi"] <= cleaned["ap_lo"]:
        raise ValueError("Systolic blood pressure (ap_hi) must be greater than diastolic (ap_lo).")

    return cleaned


def pipeline(form_input: dict):
    cleaned = validate_input(form_input)
    df = pd.DataFrame([cleaned])[FEATURE_COLS].copy()
    df[SCALED_COLS] = scaler.transform(df[SCALED_COLS])
    return df.to_numpy(dtype="float32")


def predict(model_input):
    prediction = model.predict(model_input, verbose=0)
    probability = float(prediction[0][0])
    label = int(probability >= 0.5)

    return {
        "label": label,
        "probability": probability,
    }
