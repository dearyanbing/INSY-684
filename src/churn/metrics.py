"""Prometheus metrics for the prediction API.

The API (src/churn/api.py) calls record_prediction(score, latency_seconds) once per
prediction, record_request(path, status) for every HTTP request, and serves
everything at GET /metrics, which Prometheus scrapes.

Grafana then reads these from Prometheus (see monitoring/prometheus.yml).
"""
from prometheus_client import Counter, Gauge, Histogram

from churn.config import DECISION_THRESHOLD

PREDICTIONS = Counter(
    "churn_predictions_total",
    "Number of predictions served, split by decision",
    ["decision"],  # "offer" or "no_offer"
)

SCORE = Histogram(
    "churn_prediction_score",
    "Distribution of predicted churn probability",
    buckets=[0.1, 0.2, 0.3, 0.4, DECISION_THRESHOLD, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

LATENCY = Histogram(
    "churn_prediction_latency_seconds",
    "Time to compute one prediction",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)

REQUESTS = Counter(
    "churn_api_requests_total",
    "HTTP requests handled by the API, by endpoint and status code",
    ["endpoint", "status"],
)

ERRORS = Counter(
    "churn_api_errors_total",
    "Requests that ended with an HTTP error (4xx or 5xx), by endpoint and status code",
    ["endpoint", "status"],
)

# Only these paths get their own label; anything else (typos, scanners) is "other",
# so a flood of random URLs can't create thousands of time series.
KNOWN_ENDPOINTS = {"/health", "/predict", "/predict/batch", "/feedback", "/metrics"}

MODEL_LOADED = Gauge(
    "churn_model_loaded",
    "1 if the API has the @champion model loaded, 0 if loading failed",
)


def decision(score: float, threshold: float = DECISION_THRESHOLD) -> str:
    return "offer" if score >= threshold else "no_offer"


def record_request(path: str, status_code: int) -> None:
    """Count one HTTP request, and also as an error if it failed (4xx/5xx).
    Called by the API middleware for every request."""
    endpoint = path if path in KNOWN_ENDPOINTS else "other"
    status = str(status_code)
    REQUESTS.labels(endpoint=endpoint, status=status).inc()
    if status_code >= 400:
        ERRORS.labels(endpoint=endpoint, status=status).inc()


def record_prediction(score: float, latency_seconds: float) -> str:
    """Update all metrics for one prediction and return the decision."""
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"score must be between 0 and 1, got {score}")
    d = decision(score)
    PREDICTIONS.labels(decision=d).inc()
    SCORE.observe(score)
    LATENCY.observe(latency_seconds)
    return d
