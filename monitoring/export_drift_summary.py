
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

JSON_PATH = PROJECT_ROOT / "monitoring" / "drift_results.json"
CSV_PATH = PROJECT_ROOT / "monitoring" / "drift_summary.csv"


# Load Evidently JSON results
with open(JSON_PATH, "r", encoding="utf-8") as file:
    report_data = json.load(file)


# Extract overall drift information
metrics = report_data["metrics"]

overall_metric = next(
    metric for metric in metrics
    if metric["config"]["type"].endswith("DriftedColumnsCount")
)

drifted_count = int(overall_metric["value"]["count"])
drift_share = overall_metric["value"]["share"]


# Extract individual feature results
rows = []

for metric in metrics:

    if not metric["config"]["type"].endswith("ValueDrift"):
        continue

    column = metric["config"]["column"]
    distance = metric["value"]
    method = metric["config"]["method"]
    threshold = metric["config"]["threshold"]

    rows.append({
        "feature": column,
        "drift_method": method,
        "drift_distance": distance,
        "threshold": threshold,
        "drift_detected": distance >= threshold,
        "total_drifted_features": drifted_count,
        "dataset_drift_share": drift_share,
    })


# Create and save CSV
df = pd.DataFrame(rows)

df.to_csv(CSV_PATH, index=False)

print("Drift summary exported successfully!")
print(f"CSV saved at: {CSV_PATH}")
print("\nDrift summary:")
print(df.to_string(index=False))
