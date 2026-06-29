import pytest

pytest.importorskip("flask")

from api import app as api_app
from src.features import build_model, split_features_target


class ReadyModelPath:
    def exists(self):
        return True

    def stat(self):
        return type("Stat", (), {"st_size": 1})()

    def __str__(self):
        return "dummy-model.pkl"


def test_health_reports_model_status(monkeypatch):
    monkeypatch.setattr(api_app, "MODEL_PATH", ReadyModelPath())

    response = api_app.app.test_client().get("/health")

    assert response.status_code == 200
    assert response.get_json()["model_ready"] is True


def test_predict_success(monkeypatch, small_training_frame, sample_payload):
    X, y = split_features_target(small_training_frame)
    model = build_model()
    model.set_params(classifier__n_estimators=10)
    model.fit(X, y)
    monkeypatch.setattr(api_app, "_model", model)

    response = api_app.app.test_client().post("/predict", json=sample_payload)

    assert response.status_code == 200
    body = response.get_json()
    assert body["prediction"] in {"Churn", "No Churn"}
    assert 0 <= body["churn_probability"] <= 1


def test_predict_rejects_missing_fields(sample_payload):
    payload = sample_payload.copy()
    payload.pop("tenure")

    response = api_app.app.test_client().post("/predict", json=payload)

    assert response.status_code == 400
    assert "tenure" in response.get_json()["missing_fields"]

