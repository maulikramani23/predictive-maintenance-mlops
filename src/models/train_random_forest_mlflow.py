
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

from src.features.preprocessing import (
    load_data,
    prepare_features_target,
    build_preprocessor
)

from src.models.train_valid_test import split_data_three_ways


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# MLflow configuration
TRACKING_DB_PATH = PROJECT_ROOT / "mlflow.db"
TRACKING_URI = f"sqlite:///{TRACKING_DB_PATH.as_posix()}"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("Predictive Maintenance")

print("MLflow tracking configured successfully!")


def train_random_forest():

    # Load dataset
    df = load_data()

    # Separate features and target
    X, y = prepare_features_target(df)

    # Split into training, validation and test sets
    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_data_three_ways(X, y)
    )

    # Random Forest parameters
    model_params = {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1
    }

    with mlflow.start_run(run_name="Random Forest v1"):

        # Log parameters
        mlflow.log_params(model_params)
        mlflow.log_param("algorithm", "RandomForestClassifier")
        mlflow.log_param("training_records", len(X_train))
        mlflow.log_param("validation_records", len(X_val))
        mlflow.log_param("test_records", len(X_test))

        # Build pipeline
        model = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", RandomForestClassifier(**model_params))
            ]
        )

        # Train model
        print("\nTraining Random Forest...")
        model.fit(X_train, y_train)

        print("Random Forest training completed!")

        # Predict probabilities on validation data
        val_probabilities = model.predict_proba(X_val)[:, 1]

        # Test different thresholds on validation data
        thresholds = [
            0.1, 0.2, 0.3, 0.4, 0.5,
            0.6, 0.7, 0.8, 0.9
        ]

        results = []

        for threshold in thresholds:

            predictions = (
                val_probabilities >= threshold
            ).astype(int)

            precision = precision_score(
                y_val, predictions, zero_division=0
            )

            recall = recall_score(
                y_val, predictions, zero_division=0
            )

            f1 = f1_score(
                y_val, predictions, zero_division=0
            )

            results.append({
                "Threshold": threshold,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1
            })

        results_df = pd.DataFrame(results)

        # Select threshold using validation F1
        best_row = results_df.loc[
            results_df["F1-score"].idxmax()
        ]

        best_threshold = float(best_row["Threshold"])

        print("\n--- VALIDATION RESULTS ---")
        print(results_df.to_string(index=False))

        print("\nSelected threshold:", best_threshold)

        # Calculate validation PR-AUC
        validation_pr_auc = average_precision_score(
            y_val, val_probabilities
        )

        # Log validation metrics
        mlflow.log_metrics({
            "validation_precision": float(best_row["Precision"]),
            "validation_recall": float(best_row["Recall"]),
            "validation_f1": float(best_row["F1-score"]),
            "validation_pr_auc": float(validation_pr_auc)
        })

        mlflow.log_param(
            "selected_threshold", best_threshold
        )

        # Save model and threshold results
        model_dir = PROJECT_ROOT / "models"
        report_dir = PROJECT_ROOT / "reports"

        model_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / "random_forest_model.pkl"
        threshold_path = model_dir / "random_forest_threshold.txt"
        report_path = report_dir / "random_forest_threshold_results.csv"

        import joblib

        joblib.dump(model, model_path)

        threshold_path.write_text(
            str(best_threshold),
            encoding="utf-8"
        )

        results_df.to_csv(report_path, index=False)

        # Log artifacts
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(threshold_path))
        mlflow.log_artifact(str(report_path))

        # Log model
        mlflow.sklearn.log_model(
    sk_model=model,
    name="random_forest_model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

        print("\nRandom Forest model logged to MLflow!")
        print("Run ID:", mlflow.active_run().info.run_id)


if __name__ == "__main__":
    train_random_forest()
