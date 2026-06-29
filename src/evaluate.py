import json
import os

import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from src.config import (
    CLASSIFICATION_REPORT_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PLOTS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import load_raw_data
from src.features import split_features_target

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def evaluate_model(model, X_test, y_test):
    """Calculate metrics and plot data for a fitted model."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, predictions)
    fpr, tpr, _ = roc_curve(y_test, probabilities)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "test_size": int(len(y_test)),
        "positive_rate": float(y_test.mean()),
        "confusion_matrix": cm.tolist(),
    }
    report = classification_report(y_test, predictions, output_dict=True)
    plot_data = {
        "confusion_matrix": cm,
        "roc_curve": (fpr, tpr),
    }
    return metrics, report, plot_data


def save_evaluation_artifacts(metrics, report, plot_data) -> None:
    """Write metrics and plots to disk."""
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with CLASSIFICATION_REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    cm = plot_data["confusion_matrix"]
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], ["No churn", "Churn"])
    plt.yticks([0, 1], ["No churn", "Churn"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    fpr, tpr = plot_data["roc_curve"]
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curve.png", dpi=150)
    plt.close()


def evaluate():
    """Evaluate the saved model on the held-out test split."""
    model = joblib.load(MODEL_PATH)
    df = load_raw_data()
    X, y = split_features_target(df)
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    metrics, report, plot_data = evaluate_model(model, X_test, y_test)
    save_evaluation_artifacts(metrics, report, plot_data)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    evaluate()

