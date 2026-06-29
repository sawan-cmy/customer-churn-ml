from flask import Flask, jsonify, request

from src.config import MODEL_PATH
from src.predict import load_model, missing_fields, predict_customer

app = Flask(__name__)
_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model(MODEL_PATH)
    return _model


@app.get("/health")
def health():
    model_ready = MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0
    status_code = 200 if model_ready else 503
    return (
        jsonify(
            {
                "status": "ok" if model_ready else "model_missing",
                "model_ready": model_ready,
                "model_path": str(MODEL_PATH),
            }
        ),
        status_code,
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400

    missing = missing_fields(payload)
    if missing:
        return jsonify({"error": "Missing required fields", "missing_fields": missing}), 400

    try:
        result = predict_customer(get_model(), payload)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
