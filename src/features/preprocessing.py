
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")

    return df


# ============================================================
# 3. SEPARATE FEATURES AND TARGET
# ============================================================

def prepare_features_target(df):

    # Input features
    feature_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    # Target variable
    target_column = "Machine failure"

    X = df[feature_columns].copy()

    y = df[target_column].copy()

    print("\nFeatures and target separated successfully!")

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    return X, y


# ============================================================
# 4. TRAIN-TEST SPLIT
# ============================================================

def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTrain-test split completed!")

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    return X_train, X_test, y_train, y_test


# ============================================================
# 5. BUILD PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor():

    # Numerical features
    numerical_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    # Categorical features
    categorical_features = ["Type"]

    # Numerical preprocessing
    numerical_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler())
        ]
    )

    # Categorical preprocessing
    categorical_transformer = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    # Combine both transformations
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_transformer,
                numerical_features
            ),
            (
                "categorical",
                categorical_transformer,
                categorical_features
            )
        ]
    )

    return preprocessor


# ============================================================
# 6. EXECUTE PREPROCESSING
# ============================================================

if __name__ == "__main__":

    # Load dataset
    df = load_data()

    # Separate features and target
    X, y = prepare_features_target(df)

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Create preprocessing pipeline
    preprocessor = build_preprocessor()

    # Fit transformations ONLY on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply learned transformations to testing data
    X_test_processed = preprocessor.transform(X_test)

    # Display results
    print("\n--- PREPROCESSING RESULTS ---")

    print(f"Original training shape: {X_train.shape}")
    print(f"Processed training shape: {X_train_processed.shape}")

    print(f"Original testing shape: {X_test.shape}")
    print(f"Processed testing shape: {X_test_processed.shape}")

    print("\nPreprocessing completed successfully!")
