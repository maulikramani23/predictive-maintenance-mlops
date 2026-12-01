
from pathlib import Path
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Import our existing preprocessing functions
from src.features.preprocessing import (
    load_data,
    prepare_features_target,
    split_data,
    build_preprocessor
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "machine_failure_model.pkl"


# ============================================================
# 2. MODEL TRAINING FUNCTION
# ============================================================

def train_model():

    # Load dataset
    df = load_data()

    # Separate features and target
    X, y = prepare_features_target(df)

    # Split training and testing data
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Create preprocessing pipeline
    preprocessor = build_preprocessor()

    # Create complete machine learning pipeline
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),

            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42
                )
            )
        ]
    )

    # Train the complete pipeline
    print("\nTraining Logistic Regression model...")

    model_pipeline.fit(X_train, y_train)

    print("Model training completed!")

    # Evaluate predictions on the test data
    y_predictions = model_pipeline.predict(X_test)

    # Calculate failure probabilities
    y_probabilities = model_pipeline.predict_proba(X_test)[:, 1]

    # Create model directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save the complete pipeline
    joblib.dump(model_pipeline, MODEL_PATH)

    print(f"\nModel saved successfully: {MODEL_PATH}")

    return model_pipeline, X_test, y_test, y_predictions, y_probabilities


# ============================================================
# 3. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    train_model()
