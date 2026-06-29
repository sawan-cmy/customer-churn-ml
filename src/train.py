import joblib
from sklearn.model_selection import train_test_split

from src.config import MODEL_PATH, RANDOM_STATE, TEST_SIZE
from src.data_loader import load_raw_data
from src.evaluate import evaluate_model, save_evaluation_artifacts
from src.features import build_model, build_processed_frame, save_processed_data, split_features_target


def train():
    """Train the churn model and write reproducible artifacts."""
    df = load_raw_data()
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_model()
    model.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    save_processed_data(build_processed_frame(df))

    metrics, report, plot_data = evaluate_model(model, X_test, y_test)
    save_evaluation_artifacts(metrics, report, plot_data)

    print(f"Model saved to {MODEL_PATH}")
    print(
        "Metrics: "
        f"accuracy={metrics['accuracy']:.3f}, "
        f"precision={metrics['precision']:.3f}, "
        f"recall={metrics['recall']:.3f}, "
        f"f1={metrics['f1']:.3f}, "
        f"roc_auc={metrics['roc_auc']:.3f}"
    )


if __name__ == "__main__":
    train()
