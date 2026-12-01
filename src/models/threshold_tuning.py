
from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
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
# 2. THRESHOLD EVALUATION
# ============================================================

def tune_thresholds():

    # Load dataset
    df = load_data()

    # Separate features and target
    X, y = prepare_features_target(df)

    # Recreate test split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Get failure probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # Thresholds to compare
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]

    results = []

    print("\n--- THRESHOLD COMPARISON ---")

    for threshold in thresholds:

        # Convert probabilities into binary predictions
        predictions = (probabilities >= threshold).astype(int)

        # Calculate metrics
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

        # Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        results.append({
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "True Positives": tp,
            "False Positives": fp,
            "False Negatives": fn
        })

    # Convert results into a DataFrame
    results_df = pd.DataFrame(results)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Save results
    output_path = (
        PROJECT_ROOT
        / "reports"
        / "threshold_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")


# ============================================================
# 3. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    tune_thresholds()
