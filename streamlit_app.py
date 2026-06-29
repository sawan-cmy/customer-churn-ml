import json

import pandas as pd
import streamlit as st

from src.config import METRICS_PATH
from src.predict import load_model, predict_customer


CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


@st.cache_resource
def cached_model():
    return load_model()


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return {}
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_payload() -> dict:
    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", CATEGORICAL_OPTIONS["gender"])
        senior = st.checkbox("Senior citizen")
        partner = st.selectbox("Partner", CATEGORICAL_OPTIONS["Partner"])
        dependents = st.selectbox("Dependents", CATEGORICAL_OPTIONS["Dependents"])
        tenure = st.slider("Tenure", 0, 72, 12)

    with col2:
        phone = st.selectbox("Phone service", CATEGORICAL_OPTIONS["PhoneService"])
        multiple = st.selectbox("Multiple lines", CATEGORICAL_OPTIONS["MultipleLines"])
        internet = st.selectbox("Internet service", CATEGORICAL_OPTIONS["InternetService"])
        security = st.selectbox("Online security", CATEGORICAL_OPTIONS["OnlineSecurity"])
        backup = st.selectbox("Online backup", CATEGORICAL_OPTIONS["OnlineBackup"])

    with col3:
        protection = st.selectbox("Device protection", CATEGORICAL_OPTIONS["DeviceProtection"])
        tech = st.selectbox("Tech support", CATEGORICAL_OPTIONS["TechSupport"])
        tv = st.selectbox("Streaming TV", CATEGORICAL_OPTIONS["StreamingTV"])
        movies = st.selectbox("Streaming movies", CATEGORICAL_OPTIONS["StreamingMovies"])
        contract = st.selectbox("Contract", CATEGORICAL_OPTIONS["Contract"])

    col4, col5, col6 = st.columns(3)
    with col4:
        paperless = st.selectbox("Paperless billing", CATEGORICAL_OPTIONS["PaperlessBilling"])
    with col5:
        payment = st.selectbox("Payment method", CATEGORICAL_OPTIONS["PaymentMethod"])
    with col6:
        monthly = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=70.0)
        total = st.number_input("Total charges", min_value=0.0, max_value=10000.0, value=900.0)

    return {
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }


def main():
    st.set_page_config(page_title="Customer Churn Predictor", page_icon=":bar_chart:", layout="wide")
    st.title("Customer Churn Predictor")

    metrics = load_metrics()
    if metrics:
        metric_cols = st.columns(4)
        metric_cols[0].metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
        metric_cols[1].metric("Recall", f"{metrics.get('recall', 0):.3f}")
        metric_cols[2].metric("F1", f"{metrics.get('f1', 0):.3f}")
        metric_cols[3].metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")

    with st.form("prediction_form"):
        payload = build_payload()
        submitted = st.form_submit_button("Predict churn")

    if submitted:
        try:
            result = predict_customer(cached_model(), payload)
        except FileNotFoundError:
            st.error("Model artifact not found. Run python -m src.train first.")
            return

        probability = result["churn_probability"]
        st.subheader(result["prediction"])
        st.progress(probability)
        result_cols = st.columns(3)
        result_cols[0].metric("Churn probability", f"{probability:.1%}")
        result_cols[1].metric("Risk", result["risk_label"])
        result_cols[2].metric("Prediction code", result["prediction_code"])
        st.dataframe(pd.DataFrame([payload]), use_container_width=True)


if __name__ == "__main__":
    main()
