
from pathlib import Path
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

from src.features.preprocessing import (
    load_data,
    prepare_features_target
)

from src.models.train_valid_test import (
    split_data_three_ways
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "machine_failure_model_v2.pkl"
)

THRESHOLD_PATH = (
    PROJECT_ROOT
    / "models"
    / "selected_threshold.txt"
)


# ============================================================
# 2. FINAL MODEL EVALUATION
# ============================================================

def evaluate_model():

    # Check required files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Selected threshold not found: {THRESHOLD_PATH}"
        )

    # Load dataset
    df = load_data()

    # Separate features and target
    X, y = prepare_features_target(df)

    # Recreate the same three-way split
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data_three_ways(X, y)

    # Load trained model
    print("\nLoading trained model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")

    # Load selected threshold
    threshold = float(
        THRESHOLD_PATH.read_text(
            encoding="utf-8"
        ).strip()
    )

    print(f"\nSelected threshold: {threshold:.2f}")

    # Generate failure probabilities on test data
    probabilities = model.predict_proba(X_test)[:, 1]

    # Convert probabilities into binary predictions
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Calculate evaluation metrics
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    # Display final metrics
    print("\n--- FINAL TEST RESULTS ---")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    # Calculate confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\n--- CONFUSION MATRIX ---")

    print(cm)

    print(f"\nTrue Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives:  {tp}")

    # Display classification report
    print("\n--- CLASSIFICATION REPORT ---")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "No Failure",
                "Failure"
            ],
            zero_division=0
        )
    )


# ============================================================
# 3. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    evaluate_model()
