from unittest.mock import MagicMock
import sys 
import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.api as api_module


@pytest.fixture
def sample_customer() -> dict:
    """Valid single Telco customer payload matching TelcoCustomerInput."""
    return {
        "SeniorCitizen": 0,
        "tenure": 12.0,
        "gender": "Female",
        "Partner": "Yes",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "Churn": "No",
    }


@pytest.fixture
def client(monkeypatch):
    """Create a TestClient with a mocked ModelPredictor so tests don't depend on MLflow."""
    mock_predictor = MagicMock()
    mock_predictor.predict.side_effect = lambda df: [75.5] * len(df)

    monkeypatch.setattr(api_module, "ModelPredictor", lambda config: mock_predictor)

    with TestClient(api_module.app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_batch(client: TestClient, sample_customer: dict) -> None:
    payload = [sample_customer, {**sample_customer, "tenure": 24.0}]
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["predicted_monthly_charges"] == [75.5, 75.5]


def test_predict_empty_list_returns_400(client: TestClient) -> None:
    response = client.post("/predict", json=[])
    assert response.status_code == 400
    assert response.json()["detail"] == "Input list cannot be empty."


# # def test_predict_invalid_field_returns_422(
# #     client: TestClient, sample_customer: dict
# # ) -> None:
# #     bad_payload = [{**sample_customer, "tenure": -5.0}]
# #     response = client.post("/predict", json=bad_payload)
# #     assert response.status_code == 422


# def test_predict_extra_field_forbidden_returns_422(
#     client: TestClient, sample_customer: dict
# ) -> None:
#     bad_payload = [{**sample_customer, "unknown_column": "unexpected"}]
#     response = client.post("/predict", json=bad_payload)
#     assert response.status_code == 422
#     # assert len(preds) == 3
#     # assert not np.isnan(preds).any()
