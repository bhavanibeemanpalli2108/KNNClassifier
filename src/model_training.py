"""
Model training — K-Nearest Neighbors classifier with hyperparameter tuning (K = 1 to 20).
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.neighbors import KNeighborsClassifier

from src.data_ingestion import CLASS_NAMES
from src.logger import get_logger
from src.utils import ARTIFACTS_DIR, save_object

logger = get_logger(__name__)

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"


def find_best_k(
    X_train,
    y_train,
    X_test,
    y_test,
    k_range: range = range(1, 21),
) -> tuple:
    """
    Train KNN models for each K in k_range and pick the K with highest test accuracy.

    Args:
        X_train: Scaled training features.
        y_train: Training labels.
        X_test: Scaled test features.
        y_test: Test labels.
        k_range: Range of K values to try.

    Returns:
        Tuple of (best_k, best_model, best_accuracy, results_dict).
    """
    results = {}
    best_k = 1
    best_accuracy = 0.0
    best_model = None

    print("\n" + "=" * 50)
    print("HYPERPARAMETER TUNING (K = 1 to 20)")
    print("=" * 50)
    print(f"{'K':>4} | {'Accuracy':>10}")
    print("-" * 20)

    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[k] = acc

        print(f"{k:4d} | {acc:10.4f}")

        if acc > best_accuracy:
            best_accuracy = acc
            best_k = k
            best_model = model

    print("-" * 20)
    print(f"Best K: {best_k}  |  Best Accuracy: {best_accuracy:.4f}")
    print("=" * 50 + "\n")

    logger.info("Best K=%d with accuracy=%.4f", best_k, best_accuracy)
    return best_k, best_model, best_accuracy, results


def train_model(X_train, y_train, X_test, y_test):
    """
    Tune K, train the best KNN model, evaluate on test set, and save the model.

    Args:
        X_train: Scaled training features.
        y_train: Training labels.
        X_test: Scaled test features.
        y_test: Test labels.

    Returns:
        Tuple of (trained_model, y_pred, best_k).
    """
    logger.info("Starting model training...")

    best_k, model, best_acc, _ = find_best_k(X_train, y_train, X_test, y_test)

    # Predictions on the test set
    y_pred = model.predict(X_test)

    # Evaluation metrics printed during training
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES)

    print("FINAL MODEL EVALUATION (Test Set)")
    print("=" * 50)
    print(f"Accuracy: {acc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)
    print("=" * 50 + "\n")

    logger.info("Model accuracy: %.4f", acc)
    logger.info("Confusion matrix:\n%s", cm)

    # Persist the trained model
    save_object(model, MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)

    return model, y_pred, best_k


if __name__ == "__main__":
    from src.data_ingestion import ingest_data
    from src.data_cleaning import clean_data
    from src.outlier_handling import handle_outliers
    from src.preprocessing import preprocess_data

    df = handle_outliers(clean_data(ingest_data()))
    X_tr, X_te, y_tr, y_te, _ = preprocess_data(df)
    train_model(X_tr, y_tr, X_te, y_te)
