import pandas as pd
import pytest


@pytest.fixture
def sample_payload():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }


@pytest.fixture
def small_training_frame(sample_payload):
    rows = []
    for index in range(12):
        row = sample_payload.copy()
        row["tenure"] = index + 1
        row["MonthlyCharges"] = 25 + index * 5
        row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
        row["Contract"] = "Month-to-month" if index % 2 else "Two year"
        row["InternetService"] = "Fiber optic" if index % 3 else "DSL"
        row["Churn"] = "Yes" if index % 3 == 0 else "No"
        rows.append(row)
    return pd.DataFrame(rows)
