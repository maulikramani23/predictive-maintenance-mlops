
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, HTTPException
from prometheus_client import (
    CollectorRegistry,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from fastapi.responses import Response


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "monitoring" / "drift_summary.csv"

app = FastAPI(title="Predictive Maintenance Metrics Exporter")

# Create a separate Prometheus registry
registry = CollectorRegistry()

# Overall monitoring metrics
drift_share_gauge = Gauge(
    "pm_dataset_drift_share",
    "Share of features affected by data drift",
    registry=registry,
)

drifted_count_gauge = Gauge(
    "pm_drifted_features_count",
    "Number of features affected by data drift",
    registry=registry,
)

# Feature-level metrics
feature_drift_gauge = Gauge(
    "pm_feature_drift_detected",
    "Whether a feature has drifted: 1 = yes, 0 = no",
    ["feature"],
    registry=registry,
)

feature_distance_gauge = Gauge(
    "pm_feature_drift_distance",
    "Measured feature drift distance",
    ["feature"],
    registry=registry,
)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/metrics")
def metrics():

    if not CSV_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Drift summary CSV not found. Run data drift monitoring first.",
        )

    df = pd.read_csv(CSV_PATH)

    if df.empty:
        raise HTTPException(
            status_code=503,
            detail="Drift summary CSV is empty.",
        )

    # Update overall metrics
    drift_share_gauge.set(
        float(df["dataset_drift_share"].iloc[0])
    )

    drifted_count_gauge.set(
        int(df["drift_detected"].sum())
    )

    # Remove previous feature labels before refreshing
    feature_drift_gauge.clear()
    feature_distance_gauge.clear()

    # Update feature-level metrics
    for _, row in df.iterrows():

        feature = str(row["feature"])

        feature_drift_gauge.labels(
            feature=feature
        ).set(
            int(bool(row["drift_detected"]))
        )

        feature_distance_gauge.labels(
            feature=feature
        ).set(
            float(row["drift_distance"])
        )

    return Response(
        content=generate_latest(registry),
        media_type=CONTENT_TYPE_LATEST,
    )
