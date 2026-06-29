from src.data_loader import load_raw_data
from src.features import FEATURE_COLUMNS, build_model, split_features_target
from src.predict import predict_customer, risk_label


def test_load_raw_data_has_expected_shape():
    df = load_raw_data()
    assert df.shape == (7043, 21)
    assert "Churn" in df.columns


def test_split_features_target_removes_target_and_id():
    df = load_raw_data().head(5)
    X, y = split_features_target(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert y.tolist() == [0, 0, 1, 0, 1]


def test_model_pipeline_can_fit_and_predict(small_training_frame, sample_payload):
    X, y = split_features_target(small_training_frame)
    model = build_model()
    model.set_params(classifier__n_estimators=10)
    model.fit(X, y)

    result = predict_customer(model, sample_payload)

    assert result["prediction"] in {"Churn", "No Churn"}
    assert 0 <= result["churn_probability"] <= 1
    assert result["risk_label"] in {"Low", "Medium", "High"}


def test_risk_label_boundaries():
    assert risk_label(0.1) == "Low"
    assert risk_label(0.35) == "Medium"
    assert risk_label(0.65) == "High"
