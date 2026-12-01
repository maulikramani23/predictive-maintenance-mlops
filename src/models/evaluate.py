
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
    prepare_features_target,
    split_data
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "machine_failure_model.pkl"
)


# ============================================================
# 2. MODEL EVALUATION
# ============================================================

def evaluate_model():

    # Load dataset
    df = load_data()

    # Separate features and target
    X, y = prepare_features_target(df)

    # Recreate the same test split used during training
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Load trained pipeline
    print("\nLoading trained model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")

    # Generate predictions
    y_predictions = model.predict(X_test)

    # Generate failure probabilities
    y_probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_predictions)

    precision = precision_score(
        y_test,
        y_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_probabilities)

    pr_auc = average_precision_score(
        y_test,
        y_probabilities
    )

    # Display metrics
    print("\n--- MODEL EVALUATION RESULTS ---")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    # Display confusion matrix
    print("\n--- CONFUSION MATRIX ---")

    cm = confusion_matrix(
        y_test,
        y_predictions,
        labels=[0, 1]
    )

    print(cm)

    # Detailed classification report
    print("\n--- CLASSIFICATION REPORT ---")

    print(
        classification_report(
            y_test,
            y_predictions,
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
