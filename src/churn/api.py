"""Prediction API for the Telco churn model.

Endpoints
    GET  /health          is the API up, and is a model loaded?
    POST /predict         one customer  -> churn probability + send_offer
    POST /predict/batch   list of customers -> one result per customer
    POST /feedback        the real outcome for an earlier /predict (fills actual_churn)
    GET  /metrics         Prometheus metrics (scraped by monitoring/prometheus.yml)

The model is the registered @champion in MLflow (MODEL_URI). Every prediction is
logged to PostgreSQL when DATABASE_URL is set (churn.prediction_log), and counted
in the Prometheus metrics (churn.metrics) that the Grafana dashboard reads.

Run locally:
    uvicorn churn.api:app --reload --port 8000     then open http://localhost:8000/docs
In docker compose the `api` service runs this file (docker/api.Dockerfile).
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from churn.config import (
    DECISION_THRESHOLD,
    FEATURE_COLS,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)
from churn.metrics import MODEL_LOADED, record_prediction, record_request
from churn.prediction_log import get_engine, label_prediction, log_predictions

log = logging.getLogger(__name__)

MODEL_URI = os.getenv("MODEL_URI", f"models:/{REGISTERED_MODEL_NAME}@champion")

# Filled at startup; the model is loaded again on the next request if MLflow
# wasn't ready yet (e.g. no @champion registered when the container started).
_state: dict = {"model": None, "model_version": None, "engine": None}


class Customer(BaseModel):
    """One customer, with the same 19 columns the model was trained on.
    Allowed values follow the IBM Telco data and monitoring/schema.sql."""

    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=120, description="months with the company")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(
        default=None, ge=0, description="leave empty for a new customer (treated as 0)"
    )


class Prediction(BaseModel):
    churn_probability: float
    send_offer: bool
    threshold: float
    model_version: str
    request_id: str = Field(
        description="send this to POST /feedback once the real outcome is known"
    )


class Feedback(BaseModel):
    request_id: uuid.UUID
    actual_churn: bool = Field(description="did the customer actually churn?")


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


# train.py saves the pipelines with skops, which refuses to load any type that is
# not explicitly trusted. Loading needs the same allowlist that saving used.
SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    # loss object kept by HistGradientBoostingClassifier (a Cython class, so skops
    # reports it as "_loss.<name>"; the long form is for other sklearn versions)
    "_loss.CyHalfBinomialLoss",
    "sklearn._loss._loss.CyHalfBinomialLoss",
]


def load_model():
    """Load the @champion sklearn pipeline from MLflow. Returns (model, version label)."""
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    try:
        model = mlflow.sklearn.load_model(MODEL_URI, skops_trusted_types=SKOPS_TRUSTED_TYPES)
    except TypeError as exc:
        # MLflow versions without skops support don't take this argument
        if "skops_trusted_types" not in str(exc):
            raise
        model = mlflow.sklearn.load_model(MODEL_URI)

    version = MODEL_URI
    try:  # nicer label for the logs and the dashboard, e.g. "telco-churn-classifier v3"
        name, alias = MODEL_URI.removeprefix("models:/").split("@")
        mv = mlflow.MlflowClient().get_model_version_by_alias(name, alias)
        version = f"{name} v{mv.version}"
    except Exception:
        pass
    return model, version


def _get_model():
    if _state["model"] is None:
        try:
            _state["model"], _state["model_version"] = load_model()
            MODEL_LOADED.set(1)
            log.info("Loaded model %s", _state["model_version"])
        except Exception as exc:
            MODEL_LOADED.set(0)
            log.warning("Model not available from %s: %s", MODEL_URI, exc)
            reason = f"{type(exc).__name__}: {exc}"[:500]
            raise HTTPException(
                status_code=503,
                detail=f"Could not load the model {MODEL_URI} ({reason}). If no "
                "@champion is registered yet, train one first, e.g. python -m churn.train",
            ) from exc
    return _state["model"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["engine"] = get_engine()  # None when DATABASE_URL is not set
    try:
        _get_model()
    except HTTPException:
        pass  # keep the API up; /predict retries loading
    yield


app = FastAPI(
    title="Telco churn prediction API",
    description="Scores customers with the @champion model and decides who gets a retention offer.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def count_requests(request: Request, call_next):
    """Count every request (and every 4xx/5xx as an error) for Prometheus."""
    try:
        response = await call_next(request)
    except Exception:
        record_request(request.url.path, 500)  # unhandled crash
        raise
    record_request(request.url.path, response.status_code)
    return response


def _score(customers: list[Customer], endpoint: str) -> list[Prediction]:
    model = _get_model()
    start = time.perf_counter()

    df = pd.DataFrame([c.model_dump() for c in customers])[FEATURE_COLS]
    # Same rule as data.clean(): a blank TotalCharges means a new customer, so 0
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0).astype(float)
    scores = model.predict_proba(df)[:, 1]

    latency = (time.perf_counter() - start) / len(customers)
    version = _state["model_version"] or MODEL_URI
    request_id = uuid.uuid4()  # one per API call; logged with every row
    results = []
    for score in scores:
        decision = record_prediction(float(score), latency)
        results.append(
            Prediction(
                churn_probability=round(float(score), 4),
                send_offer=decision == "offer",
                threshold=DECISION_THRESHOLD,
                model_version=version,
                request_id=str(request_id),
            )
        )

    log_predictions(
        _state["engine"], df, scores,
        model_version=version, endpoint=endpoint, request_id=request_id,
    )
    return results


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _state["model"] is not None,
        "model_uri": MODEL_URI,
        "model_version": _state["model_version"],
        "prediction_logging": _state["engine"] is not None,
    }


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return _score([customer], endpoint="/predict")[0]


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(customers: list[Customer]):
    if not customers:
        raise HTTPException(status_code=422, detail="Send at least one customer")
    return BatchPrediction(predictions=_score(customers, endpoint="/predict/batch"))


@app.post("/feedback")
def feedback(fb: Feedback):
    """Record whether the customer from an earlier /predict really churned."""
    if _state["engine"] is None:
        raise HTTPException(status_code=503, detail="Prediction logging is off (no DATABASE_URL)")
    try:
        updated = label_prediction(_state["engine"], fb.request_id, fb.actual_churn)
    except ValueError as exc:  # a /predict/batch request
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if updated == 0:
        raise HTTPException(
            status_code=404, detail=f"No logged prediction with request_id {fb.request_id}"
        )
    return {"request_id": str(fb.request_id), "actual_churn": fb.actual_churn}


@app.get("/metrics")
def metrics():
    """Prometheus metrics in text format."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
