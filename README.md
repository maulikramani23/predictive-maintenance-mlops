# End-to-End MLOps Pipeline for Predictive Maintenance

## Project Overview

This project implements an end-to-end Machine Learning Operations (MLOps) pipeline for predicting machine failures using the AI4I 2020 Predictive Maintenance Dataset.

The pipeline covers data validation, preprocessing, model training, experiment tracking, model serving through a REST API, automated testing, containerization, data drift monitoring, and visualization using Grafana.

The objective is to demonstrate how machine learning can be developed, deployed, and monitored in an industrial predictive maintenance use case.

## Architecture

The project follows this workflow:

1. **Data Source:** AI4I 2020 Predictive Maintenance Dataset.
2. **Data Validation:** Pandera.
3. **Data Processing:** Pandas and NumPy.
4. **Model Training:** Scikit-learn.
5. **Experiment Tracking:** MLflow with a local SQLite backend.
6. **Model Serving:** FastAPI and Uvicorn.
7. **Testing:** Pytest and HTTPX.
8. **Containerization:** Docker.
9. **CI Pipeline:** GitHub Actions.
10. **Data Drift Monitoring:** Evidently.
11. **Metrics Collection:** Prometheus.
12. **Visualization:** Grafana.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| Pandas / NumPy | Data processing |
| Pandera | Data validation |
| Scikit-learn | Machine learning |
| MLflow | Experiment tracking |
| FastAPI | Model API |
| Uvicorn | API server |
| Pytest / HTTPX | Automated testing |
| Docker | Containerization |
| GitHub Actions | Continuous integration |
| Evidently | Data drift detection |
| Prometheus | Metrics collection |
| Grafana | Monitoring dashboard |

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

- Total records: 10,000
- Total columns: 14
- Target variable: `Machine failure`
- Failure cases: 339
- Non-failure cases: 9,661

Selected input features:

- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

UDI, Product ID, and failure subtype columns are excluded from model training to avoid data leakage.

The dataset is highly imbalanced, with approximately 3.39% failure cases.

## Machine Learning Models

Two classification models were developed and evaluated:

- Logistic Regression
- Random Forest Classifier

The Random Forest model uses 200 estimators, maximum depth 10, balanced class weights, and a classification threshold of 0.60 selected using validation data.

### Model Evaluation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.9485 | 0.9725 |
| Precision | 0.3478 | 0.5844 |
| Recall | 0.5882 | 0.6618 |
| F1-score | 0.4372 | 0.6207 |
| ROC-AUC | 0.9046 | 0.9725 |
| PR-AUC | 0.4087 | 0.6880 |

The Random Forest model achieved better results across the reported evaluation metrics and was selected for API deployment.

Its test confusion matrix was:

| | Predicted No Failure | Predicted Failure |
|---|---:|---:|
| Actual No Failure | 1900 | 32 |
| Actual Failure | 23 | 45 |

The model detected 45 of 68 actual failures in the test set.

**Note:** Both models were evaluated on the project test split for comparison. This split should not be considered a completely untouched final evaluation set.

## Experiment Tracking with MLflow

MLflow is used to track model experiments and evaluation metrics.

The tracking backend uses a local SQLite database (`mlflow.db`).

Start the MLflow UI from the project root:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open:

http://127.0.0.1:5000

## API Deployment

The trained Random Forest model is served through FastAPI.

### Start the API

```bash
python -m uvicorn src.api.main:app --reload
```

API base URL:

http://127.0.0.1:8000

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API health |
| POST | `/predict` | Predicts machine failure |

Interactive API documentation:

http://127.0.0.1:8000/docs

### Example Prediction Request

```json
{
  "Type": "M",
  "Air temperature [K]": 300.5,
  "Process temperature [K]": 310.2,
  "Rotational speed [rpm]": 1500,
  "Torque [Nm]": 40.0,
  "Tool wear [min]": 120
}
```

The API returns the predicted failure class and failure probability.

## Docker Deployment

Build the API image:

```bash
docker build -t predictive-maintenance-api .
```

Run the container:

```bash
docker run -p 8000:8000 predictive-maintenance-api
```

Access the API documentation at:

http://127.0.0.1:8000/docs

## Automated Testing and CI

Pytest and HTTPX are used for automated API testing.

Run tests locally:

```bash
pytest -v tests
```

GitHub Actions automatically runs the test suite when changes are pushed to the `main` branch or a pull request is created.

## Data Drift Monitoring

Evidently is used to detect changes in the input feature distributions.

The monitoring workflow:

1. Loads the reference dataset.
2. Creates a sample representing current data.
3. Applies simulated changes to selected temperature and rotational speed features.
4. Generates a data drift report.
5. Exports drift results for monitoring.

**Important:** The dataset does not contain real chronological production data. The current-data changes are simulated to demonstrate drift detection.

The example simulation applies:

- Air temperature: +5 K
- Process temperature: +5 K
- Rotational speed: +100 rpm

The reported simulation detected drift in 3 of the 6 model input features.

## Prometheus and Grafana Monitoring

Prometheus collects metrics from the custom monitoring exporter.

The exporter exposes:

- `pm_dataset_drift_share`
- `pm_drifted_features_count`
- `pm_feature_drift_detected`
- `pm_feature_drift_distance`

Start the monitoring stack from the project root:

```bash
docker compose -f docker-compose.monitoring.yml up -d
```

Start the metrics exporter in a separate terminal:

```bash
python -m uvicorn monitoring.metrics_exporter:app --host 0.0.0.0 --port 8001
```

Monitoring interfaces:

- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000
- Metrics exporter: http://localhost:8001/metrics

The Grafana dashboard displays dataset drift share, drifted feature count, and individual feature drift status.

## Project Setup

### 1. Clone the repository

```bash
git clone https://github.com/maulikramani23/predictive-maintenance-mlops.git
cd predictive-maintenance-mlops
```

### 2. Create a virtual environment

```bash
py -3.12 -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the dataset

Download the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

Place the CSV file at:

```text
data/raw/ai4i2020.csv
```

### 5. Run the project

Run the project's existing data processing and model training scripts from the project root. Start the API and monitoring components using the commands described above.

## Repository Structure

```text
predictive-maintenance-mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   └── raw/
│
├── models/
│   ├── random_forest_model.pkl
│   └── random_forest_threshold.txt
│
├── monitoring/
│   ├── data_drift.py
│   ├── export_drift_summary.py
│   ├── check_drift_alert.py
│   ├── metrics_exporter.py
│   └── prometheus.yml
│
├── src/
│   └── api/
│       └── main.py
│
├── tests/
│
├── Dockerfile
├── docker-compose.monitoring.yml
├── requirements.txt
├── requirements-docker.txt
├── .dockerignore
├── .gitignore
└── README.md
```

*The structure above describes the main project components; individual files may vary as the repository evolves.*

## Limitations

- The dataset is a benchmark dataset rather than live industrial machine data.
- Drift detection is demonstrated using simulated distribution changes.
- The model's predictions are estimates and should not be treated as guarantees of machine safety.
- Production deployment would require validation with representative real-world operating data.

## Author

**Maulik Ramani**

GitHub: https://github.com/maulikramani23
