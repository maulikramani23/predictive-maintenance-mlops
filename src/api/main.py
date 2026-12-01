
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.pkl"

THRESHOLD_PATH = (
    PROJECT_ROOT / "models" / "random_forest_threshold.txt"
)


# Load trained model
model = joblib.load(MODEL_PATH)

# Load selected threshold
threshold = float(
    THRESHOLD_PATH.read_text(encoding="utf-8")
)


# Create FastAPI application
app = FastAPI(
    title="Predictive Maintenance API",
    description="Machine failure prediction using Random Forest",
    version="1.0.0"
)


# Define input data structure
class MachineData(BaseModel):

    Type: str = Field(pattern="^[LMH]$")

    air_temperature: float = Field(
        alias="Air temperature [K]"
    )

    process_temperature: float = Field(
        alias="Process temperature [K]"
    )

    rotational_speed: int = Field(
        alias="Rotational speed [rpm]",
        gt=0
    )

    torque: float = Field(
        alias="Torque [Nm]",
        ge=0
    )

    tool_wear: int = Field(
        alias="Tool wear [min]",
        ge=0
    )


# Health endpoint
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "Random Forest",
        "threshold": threshold
    }


# Prediction endpoint
@app.post("/predict")
def predict_failure(data: MachineData):

    try:

        input_data = pd.DataFrame([{
            "Type": data.Type,
            "Air temperature [K]": data.air_temperature,
            "Process temperature [K]": data.process_temperature,
            "Rotational speed [rpm]": data.rotational_speed,
            "Torque [Nm]": data.torque,
            "Tool wear [min]": data.tool_wear
        }])

        # Predict failure probability
        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        # Apply selected threshold
        prediction = int(probability >= threshold)

        status = (
            "Failure predicted"
            if prediction == 1
            else "No failure predicted"
        )

        return {
            "failure_probability": round(probability, 4),
            "threshold": threshold,
            "prediction": prediction,
            "status": status
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
