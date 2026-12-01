
from pathlib import Path

import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
REPORT_PATH = PROJECT_ROOT / "monitoring" / "data_drift_report.html"


# Load reference data
reference_data = pd.read_csv(DATA_PATH)

# Select the features used by our ML model
features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

reference_data = reference_data[features].copy()


# Simulate a production batch
current_data = reference_data.sample(
    n=2000,
    random_state=42
).copy()

# Simulate changed machine operating conditions
current_data["Air temperature [K]"] += 5
current_data["Process temperature [K]"] += 5
current_data["Rotational speed [rpm]"] += 100


# Run data drift analysis
report = Report(
    metrics=[
        DataDriftPreset(),
    ]
)

result = report.run(
    reference_data=reference_data,
    current_data=current_data,
)

# Save HTML report
result.save_html(str(REPORT_PATH))

print("Data drift analysis completed!")
print(f"Report saved at: {REPORT_PATH}")

# Extract drift results
drift_results = result.dict()

# Save raw results for further analysis
import json

JSON_PATH = PROJECT_ROOT / "monitoring" / "drift_results.json"

with open(JSON_PATH, "w", encoding="utf-8") as file:
    json.dump(drift_results, file, indent=4, default=str)

print(f"JSON results saved at: {JSON_PATH}")