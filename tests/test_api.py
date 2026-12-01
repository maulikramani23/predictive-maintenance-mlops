
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint():

    input_data = {
        "Type": "M",
        "Air temperature [K]": 300.5,
        "Process temperature [K]": 310.2,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 120
    }

    response = client.post("/predict", json=input_data)

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["failure_probability"] <= 1
    assert result["prediction"] in [0, 1]
    assert result["status"] in [
        "Failure predicted",
        "No failure predicted"
    ]


def test_invalid_machine_type():

    input_data = {
        "Type": "X",
        "Air temperature [K]": 300.5,
        "Process temperature [K]": 310.2,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 120
    }

    response = client.post("/predict", json=input_data)

    assert response.status_code == 422
