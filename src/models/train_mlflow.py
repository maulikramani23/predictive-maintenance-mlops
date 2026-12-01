
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from src.features.preprocessing import (
    load_data,
    prepare_features_target,
    build_preprocessor
)

from src.models.train_valid_test import (
    split_data_three_ways
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "machine_failure_model_mlflow.pkl"
THRESHOLD_PATH = MODEL_DIR / "mlflow_selected_threshold.txt"
REPORT_PATH = REPORT_DIR / "mlflow_threshold_results.csv"


# Local SQLite tracking database
TRACKING_DB_PATH = PROJECT_ROOT / "mlflow.db"

# Configure MLflow to use SQLite
TRACKING_URI = f"sqlite:///{TRACKING_DB_PATH.as_posix()}"

mlflow.set_tracking_uri(TRACKING_URI)

# Create or select experiment
mlflow.set_experiment("Predictive Maintenance")

print("MLflow tracking configured successfully!")
print(f"Tracking database: {TRACKING_DB_PATH}")



# ============================================================
# 3. TRAINING AND EXPERIMENT TRACKING
# ============================================================

def train_with_mlflow():

    # Load dataset
    df = load_data()

    # Separate features and target
    X, y = prepare_features_target(df)

    # Split into train, validation and test
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data_three_ways(X, y)

    # Model configuration
    model_params = {
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 1000,
        "random_state": 42
    }

    # Start an MLflow run
    with mlflow.start_run(run_name="Logistic Regression v2"):

        # Log model parameters
        mlflow.log_params(model_params)

        mlflow.log_param("algorithm", "LogisticRegression")
        mlflow.log_param("training_records", len(X_train))
        mlflow.log_param("validation_records", len(X_val))
        mlflow.log_param("test_records", len(X_test))

        # Build complete ML pipeline
        model = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),

                (
                    "classifier",
                    LogisticRegression(**model_params)
                )
            ]
        )

        # Train model
        print("\nTraining Logistic Regression...")

        model.fit(X_train, y_train)

        print("Training completed!")

        # ====================================================
        # 4. VALIDATION: SELECT THRESHOLD
        # ====================================================

        validation_probabilities = model.predict_proba(
            X_val
        )[:, 1]

        thresholds = [
            0.1, 0.2, 0.3, 0.4, 0.5,
            0.6, 0.7, 0.8, 0.9
        ]

        results = []

        for threshold in thresholds:

            predictions = (
                validation_probabilities >= threshold
            ).astype(int)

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

            results.append({
                "Threshold": threshold,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1
            })

        results_df = pd.DataFrame(results)

        best_row = results_df.loc[
            results_df["F1-score"].idxmax()
        ]

        best_threshold = float(best_row["Threshold"])

        print("\nSelected validation threshold:", best_threshold)

        # Log validation metrics
        mlflow.log_metrics({
            "validation_precision": float(best_row["Precision"]),
            "validation_recall": float(best_row["Recall"]),
            "validation_f1": float(best_row["F1-score"])
        })

        mlflow.log_param(
            "selected_threshold",
            best_threshold
        )

        # ====================================================
        # 5. TEST: FINAL EVALUATION
        # ====================================================

        test_probabilities = model.predict_proba(
            X_test
        )[:, 1]

        test_predictions = (
            test_probabilities >= best_threshold
        ).astype(int)

        test_metrics = {
            "test_accuracy": float(
                (test_predictions == y_test).mean()
            ),

            "test_precision": float(
                precision_score(
                    y_test,
                    test_predictions,
                    zero_division=0
                )
            ),

            "test_recall": float(
                recall_score(
                    y_test,
                    test_predictions,
                    zero_division=0
                )
            ),

            "test_f1": float(
                f1_score(
                    y_test,
                    test_predictions,
                    zero_division=0
                )
            ),

            "test_roc_auc": float(
                roc_auc_score(
                    y_test,
                    test_probabilities
                )
            ),

            "test_pr_auc": float(
                average_precision_score(
                    y_test,
                    test_probabilities
                )
            )
        }

        # Log test metrics
        mlflow.log_metrics(test_metrics)

        print("\n--- TEST METRICS ---")

        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")

        # ====================================================
        # 6. SAVE MODEL AND REPORTS
        # ====================================================

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, MODEL_PATH)

        THRESHOLD_PATH.write_text(
            str(best_threshold),
            encoding="utf-8"
        )

        results_df.to_csv(
            REPORT_PATH,
            index=False
        )

        # Log artifacts in MLflow
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(THRESHOLD_PATH))
        mlflow.log_artifact(str(REPORT_PATH))

        # Log the model using MLflow's sklearn integration
        mlflow.sklearn.log_model(
            sk_model=model,
            name="machine_failure_model"
        )

        print("\nModel and reports logged to MLflow!")

        print("MLflow Run ID:", mlflow.active_run().info.run_id)


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    train_with_mlflow()
