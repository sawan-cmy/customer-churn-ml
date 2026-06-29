import joblib
import pandas as pd

from src.config import MODEL_PATH
from src.features import FEATURE_COLUMNS


def risk_label(probability: float) -> str:
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"


def missing_fields(payload: dict) -> list[str]:
    return [field for field in FEATURE_COLUMNS if field not in payload]


def load_model(path=MODEL_PATH):
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def predict_customer(model, payload: dict) -> dict:
    missing = missing_fields(payload)
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    record = {field: payload[field] for field in FEATURE_COLUMNS}
    features = pd.DataFrame([record])
    probability = float(model.predict_proba(features)[0, 1])
    prediction = int(probability >= 0.5)
    return {
        "prediction": "Churn" if prediction else "No Churn",
        "prediction_code": prediction,
        "churn_probability": round(probability, 4),
        "risk_label": risk_label(probability),
    }
