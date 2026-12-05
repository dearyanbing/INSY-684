"""Unit tests for the prediction API. A fake model stands in for the MLflow
@champion, so these run in CI without an MLflow server or a database."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from churn import api

CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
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
    "MonthlyCharges": 85.5,
    "TotalCharges": 1026.0,
}


class FakeModel:
    """Returns the same churn probability for every customer and remembers its input."""

    def __init__(self, p):
        self.p = p
        self.last_input = None

    def predict_proba(self, X):
        self.last_input = X.copy()
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


@pytest.fixture
def client(monkeypatch):
    def use_model(p):
        model = FakeModel(p)
        monkeypatch.setitem(api._state, "model", model)
        monkeypatch.setitem(api._state, "model_version", "test-model v1")
        monkeypatch.setitem(api._state, "engine", None)
        return model

    c = TestClient(api.app)  # no `with`: skips startup, so no MLflow needed
    c.use_model = use_model
    return c


def test_health(client):
    client.use_model(0.5)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_high_risk_customer_gets_offer(client):
    client.use_model(0.8)
    body = client.post("/predict", json=CUSTOMER).json()
    assert body["churn_probability"] == 0.8
    assert body["send_offer"] is True
    assert body["threshold"] == 0.45
    assert body["model_version"] == "test-model v1"


def test_low_risk_customer_gets_no_offer(client):
    client.use_model(0.2)
    assert client.post("/predict", json=CUSTOMER).json()["send_offer"] is False


def test_missing_total_charges_treated_as_zero(client):
    model = client.use_model(0.5)
    new_customer = {**CUSTOMER, "tenure": 0}
    new_customer.pop("TotalCharges")
    assert client.post("/predict", json=new_customer).status_code == 200
    assert model.last_input["TotalCharges"].iloc[0] == 0.0


def test_invalid_input_rejected(client):
    client.use_model(0.5)
    assert client.post("/predict", json={**CUSTOMER, "Contract": "Weekly"}).status_code == 422
    assert client.post("/predict", json={**CUSTOMER, "tenure": -3}).status_code == 422


def test_batch(client):
    client.use_model(0.6)
    body = client.post("/predict/batch", json=[CUSTOMER, CUSTOMER, CUSTOMER]).json()
    assert len(body["predictions"]) == 3
    assert all(p["send_offer"] for p in body["predictions"])


def test_no_model_returns_503(client, monkeypatch):
    monkeypatch.setitem(api._state, "model", None)

    def fail():
        raise RuntimeError("no @champion registered")

    monkeypatch.setattr(api, "load_model", fail)
    resp = client.post("/predict", json=CUSTOMER)
    assert resp.status_code == 503
    assert "no @champion registered" in resp.json()["detail"]  # real reason is shown
    assert "churn_model_loaded 0.0" in client.get("/metrics").text  # alert can fire


def test_load_model_passes_skops_trusted_types(monkeypatch):
    """The champion is saved with skops, which needs the same allowlist to load."""
    import mlflow
    import mlflow.sklearn

    seen = {}

    def fake_load(uri, **kwargs):
        seen.update(kwargs)
        return FakeModel(0.5)

    monkeypatch.setattr(mlflow.sklearn, "load_model", fake_load)
    monkeypatch.setattr(mlflow, "MlflowClient", lambda: None)  # skip the version lookup
    model, _ = api.load_model()
    assert isinstance(model, FakeModel)
    assert "numpy.dtype" in seen["skops_trusted_types"]
    # needed for a hist_gradient_boosting champion
    assert "_loss.CyHalfBinomialLoss" in seen["skops_trusted_types"]


def test_metrics_endpoint_counts_predictions(client):
    client.use_model(0.9)
    client.post("/predict", json=CUSTOMER)
    text = client.get("/metrics").text
    assert "churn_predictions_total" in text
    assert "churn_prediction_score_bucket" in text


def _errors(endpoint, status):
    from prometheus_client import REGISTRY

    value = REGISTRY.get_sample_value(
        "churn_api_errors_total", {"endpoint": endpoint, "status": status}
    )
    return value or 0.0


def test_invalid_input_is_counted_as_error(client):
    client.use_model(0.5)
    before = _errors("/predict", "422")
    resp = client.post("/predict", json={**CUSTOMER, "tenure": -5})
    assert resp.status_code == 422
    assert _errors("/predict", "422") == before + 1


def test_successful_request_is_counted_but_not_as_error(client):
    from prometheus_client import REGISTRY

    client.use_model(0.5)
    labels = {"endpoint": "/predict", "status": "200"}
    before = REGISTRY.get_sample_value("churn_api_requests_total", labels) or 0.0
    assert client.post("/predict", json=CUSTOMER).status_code == 200
    assert REGISTRY.get_sample_value("churn_api_requests_total", labels) == before + 1
    assert _errors("/predict", "200") == 0.0


def test_unknown_path_is_grouped_as_other(client):
    before = _errors("other", "404")
    assert client.get("/no-such-page").status_code == 404
    assert _errors("other", "404") == before + 1


@pytest.fixture
def logging_client(client, monkeypatch, tmp_path):
    """Client whose predictions are logged to a temporary SQLite database."""
    from churn.prediction_log import create_table, get_engine

    engine = get_engine(f"sqlite:///{tmp_path / 'log.db'}")
    create_table(engine)
    client.use_model(0.7)
    monkeypatch.setitem(api._state, "engine", engine)
    return client


def test_feedback_stores_the_real_outcome(logging_client):
    from churn.prediction_log import load_logged_inputs

    pred = logging_client.post("/predict", json=CUSTOMER).json()
    resp = logging_client.post(
        "/feedback", json={"request_id": pred["request_id"], "actual_churn": True}
    )
    assert resp.status_code == 200
    logged = load_logged_inputs(api._state["engine"])
    assert bool(logged["actual_churn"].iloc[0]) is True


def test_feedback_for_unknown_request_is_404(logging_client):
    resp = logging_client.post(
        "/feedback",
        json={"request_id": "00000000-0000-0000-0000-000000000000", "actual_churn": False},
    )
    assert resp.status_code == 404


def test_feedback_for_batch_request_is_409(logging_client):
    batch = logging_client.post("/predict/batch", json=[CUSTOMER, CUSTOMER]).json()
    rid = batch["predictions"][0]["request_id"]
    resp = logging_client.post("/feedback", json={"request_id": rid, "actual_churn": True})
    assert resp.status_code == 409


def test_feedback_without_logging_is_503(client):
    client.use_model(0.5)  # engine is None in the plain client
    resp = client.post(
        "/feedback",
        json={"request_id": "00000000-0000-0000-0000-000000000000", "actual_churn": True},
    )
    assert resp.status_code == 503
