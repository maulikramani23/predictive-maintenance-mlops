
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "monitoring" / "drift_summary.csv"

DRIFT_THRESHOLD = 0.5

# Load monitoring results
df = pd.read_csv(CSV_PATH)

drift_share = df["dataset_drift_share"].iloc[0]

drifted_features = df.loc[
    df["drift_detected"],
    "feature"
].tolist()

print("=== DATA DRIFT MONITORING ===")
print(f"Drift share: {drift_share:.1%}")
print(f"Alert threshold: {DRIFT_THRESHOLD:.1%}")

if drift_share >= DRIFT_THRESHOLD:
    print("\nWARNING: DATA DRIFT DETECTED!")

    print("Affected features:")

    for feature in drifted_features:
        print(f"- {feature}")

    print("\nRecommended action: Investigate changed machine operating conditions.")

else:
    print("\nSTATUS: No significant dataset drift detected.")
