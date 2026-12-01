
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

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "validation_threshold_results.csv"
)


# ============================================================
# 2. THRESHOLD TUNING
# ============================================================

def tune_thresholds():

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
    model = joblib.load(MODEL_PATH)

    # Predict failure probabilities on validation data
    probabilities = model.predict_proba(X_val)[:, 1]

    # Thresholds to compare
    thresholds = [
        0.1, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.9
    ]

    results = []

    print("\n--- VALIDATION THRESHOLD COMPARISON ---")

    for threshold in thresholds:

        # Convert probabilities into binary predictions
        predictions = (
            probabilities >= threshold
        ).astype(int)

        # Calculate metrics
        precision = precision_score(
            y_val,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            predictions,
            zero_division=0
        )

        # Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_val,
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

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    # Display results
    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Select threshold with highest validation F1
    best_row = results_df.loc[
        results_df["F1-score"].idxmax()
    ]

    best_threshold = float(best_row["Threshold"])

    print("\n--- SELECTED THRESHOLD ---")

    print(f"Threshold: {best_threshold:.2f}")
    print(f"Precision: {best_row['Precision']:.4f}")
    print(f"Recall: {best_row['Recall']:.4f}")
    print(f"F1-score: {best_row['F1-score']:.4f}")

    # Save threshold comparison
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        REPORT_PATH,
        index=False
    )

    # Save selected threshold
    threshold_path = (
        PROJECT_ROOT
        / "models"
        / "selected_threshold.txt"
    )

    threshold_path.write_text(
        str(best_threshold),
        encoding="utf-8"
    )

    print(f"\nComparison saved: {REPORT_PATH}")
    print(f"Selected threshold saved: {threshold_path}")


# ============================================================
# 3. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    tune_thresholds()
