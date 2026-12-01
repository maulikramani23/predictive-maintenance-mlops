
from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.features.preprocessing import (
    load_data,
    prepare_features_target
)

from src.models.train_valid_test import split_data_three_ways


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.pkl"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "random_forest_threshold.txt"


def evaluate_random_forest():

    # Load dataset
    df = load_data()

    X, y = prepare_features_target(df)

    # Recreate the same 60/20/20 split
    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_data_three_ways(X, y)
    )

    # Load trained model and selected threshold
    model = joblib.load(MODEL_PATH)

    threshold = float(
        THRESHOLD_PATH.read_text(encoding="utf-8")
    )

    # Predict probabilities on test data
    probabilities = model.predict_proba(X_test)[:, 1]

    # Convert probabilities into binary predictions
    predictions = (probabilities >= threshold).astype(int)

    # Calculate metrics
    print("\n--- RANDOM FOREST TEST RESULTS ---")

    print(f"Threshold:  {threshold:.2f}")
    print(f"Accuracy:   {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision:  {precision_score(y_test, predictions):.4f}")
    print(f"Recall:     {recall_score(y_test, predictions):.4f}")
    print(f"F1-score:   {f1_score(y_test, predictions):.4f}")
    print(f"ROC-AUC:    {roc_auc_score(y_test, probabilities):.4f}")
    print(f"PR-AUC:     {average_precision_score(y_test, probabilities):.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    print("\nConfusion Matrix:")
    print(cm)

    tn, fp, fn, tp = cm.ravel()

    print("\nDetailed results:")
    print(f"True Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives:  {tp}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["No Failure", "Failure"],
        zero_division=0
    ))


if __name__ == "__main__":
    evaluate_random_forest()
