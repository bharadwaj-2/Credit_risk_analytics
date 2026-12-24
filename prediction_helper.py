import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent / "Risk_Modelling_Results"
model = joblib.load(ROOT / "lightgbm.joblib")
scale = joblib.load(ROOT / "scale.joblib")
calibration = json.loads((ROOT / "calibration.json").read_text())

# First entry of each list is the baseline category dropped during training.
CATEGORIES = {
    "loan_purpose": ["Auto", "Education", "Home", "Personal"],
    "residence_type": ["Mortgage", "Owned", "Rented"],
    "loan_type": ["Secured", "Unsecured"],
}
# Lower bounds of the calibrated default probability (a policy choice).
MEDIUM_FROM, HIGH_FROM = 0.05, 0.20


def prepare_data(inputs):
    numeric = list(scale.feature_names_in_)
    data = pd.DataFrame([{c: inputs[c] for c in numeric}]).astype(float)
    data[numeric] = scale.transform(data[numeric])
    for name, values in CATEGORIES.items():
        if inputs[name] not in values:
            raise ValueError(f"Unknown {name}: {inputs[name]}")
        for value in values[1:]:
            data[f"{name}_{value}"] = int(inputs[name] == value)
    return data[list(model.feature_name_)]


def risk_category(probability):
    if probability >= HIGH_FROM:
        return "High"
    return "Medium" if probability >= MEDIUM_FROM else "Low"


def predict(inputs):
    """Return probability of default, risk category and per-feature SHAP contributions."""
    data = prepare_data(inputs)
    raw = model.predict(data, raw_score=True)[0]
    probability = float(1 / (1 + np.exp(-(calibration["slope"] * raw + calibration["intercept"]))))

    # LightGBM's built-in TreeSHAP; the last column is the base value.
    shap_values = model.predict(data, pred_contrib=True)[0][:-1]
    contributions = {}
    for column, value in zip(data.columns, shap_values):
        name = next((c for c in CATEGORIES if column.startswith(c + "_")), column)
        contributions[name] = contributions.get(name, 0.0) + float(value)
    return probability, risk_category(probability), contributions
