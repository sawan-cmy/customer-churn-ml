from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import PROCESSED_DATA_PATH, RANDOM_STATE

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class FeatureCleaner(BaseEstimator, TransformerMixin):
    """Prepare raw customer records for the model pipeline."""

    def __init__(self, feature_columns: list[str] | None = None):
        self.feature_columns = feature_columns or FEATURE_COLUMNS

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        missing = [column for column in self.feature_columns if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

        df = df[self.feature_columns].copy()
        for column in NUMERIC_FEATURES:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        for column in CATEGORICAL_FEATURES:
            df[column] = df[column].replace("", np.nan).astype("object")

        return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model input features and binary churn target."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found")

    X = df.drop(columns=[TARGET_COLUMN, ID_COLUMN], errors="ignore")
    missing = [column for column in FEATURE_COLUMNS if column not in X.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    X = X[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    if y.isna().any():
        invalid = sorted(df.loc[y.isna(), TARGET_COLUMN].dropna().unique().tolist())
        raise ValueError(f"Unexpected target values: {invalid}")
    return X, y.astype(int)


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing for numeric and categorical churn features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_model(random_state: int = RANDOM_STATE) -> Pipeline:
    """Build the end-to-end churn prediction pipeline."""
    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    return Pipeline(
        steps=[
            ("cleaner", FeatureCleaner()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def build_processed_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create a cleaned CSV-friendly copy for inspection and notebooks."""
    X, y = split_features_target(df)
    cleaned = FeatureCleaner().transform(X)
    cleaned[TARGET_COLUMN] = y
    return cleaned


def save_processed_data(
    df: pd.DataFrame, path: str | Path = PROCESSED_DATA_PATH
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


