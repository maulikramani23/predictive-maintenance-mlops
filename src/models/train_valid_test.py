
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocessing import (
    load_data,
    prepare_features_target,
    build_preprocessor
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "machine_failure_model_v2.pkl"


# ============================================================
# 2. SPLIT DATA INTO TRAIN, VALIDATION AND TEST
# ============================================================

def split_data_three_ways(X, y):

    # First split: 60% training, 40% remaining
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=42,
        stratify=y
    )

    # Second split: 20% validation, 20% testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("\n--- DATA SPLIT ---")

    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")
    print(f"Testing records: {len(X_test)}")

    print("\nFailure distribution:")

    print(
        f"Training failures: {y_train.sum()}"
    )

    print(
        f"Validation failures: {y_val.sum()}"
    )

    print(
        f"Testing failures: {y_test.sum()}"
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )


# ============================================================
# 3. TRAIN MODEL
# ============================================================

def train_model():

    # Load dataset
    df = load_data()

    # Separate features and target
    X, y = prepare_features_target(df)

    # Split into three datasets
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data_three_ways(X, y)

    # Build preprocessing pipeline
    preprocessor = build_preprocessor()

    # Create complete ML pipeline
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

    # Train using training data only
    print("\nTraining Logistic Regression...")

    model_pipeline.fit(X_train, y_train)

    print("Model training completed!")

    # Create model directory
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save trained pipeline
    joblib.dump(
        model_pipeline,
        MODEL_PATH
    )

    print(f"\nModel saved: {MODEL_PATH}")

    return (
        model_pipeline,
        X_val,
        y_val,
        X_test,
        y_test
    )


# ============================================================
# 4. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    train_model()
