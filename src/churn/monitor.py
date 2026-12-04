"""Monitoring loop: check drift and model performance every few minutes, store the
result in Postgres, expose it to Prometheus, and retrain when drift is detected.

Every MONITOR_INTERVAL seconds (default 60) it:
    1. reads the predictions logged in the last MONITOR_WINDOW_MINUTES (default 10)
    2. runs the Evidently drift check against the training data (drift_report.run_drift)
       and the performance check on labeled predictions (drift_report.run_performance)
    3. if drift is detected, calls the Prefect flow retrain_on_drift
       (flows/training_flow.py), at most once per RETRAIN_COOLDOWN_MINUTES (default 30)
    4. saves the result in the drift_metrics table (read by Grafana) and updates the
       Prometheus gauges on port MONITOR_PORT (default 8001; scraped as churn-monitor)

Run it with docker compose (service "monitor") or locally:
    DATABASE_URL=postgresql://churn:churn@localhost:5433/churn python -m churn.monitor

The retrained model is registered as @champion in MLflow. The API keeps the model it
already loaded, so restart it to serve the new one: docker compose restart api
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Callable

import pandas as pd
from prometheus_client import Counter, Gauge, start_http_server

from churn.drift_report import DRIFT_SHARE, reference_data, run_drift, run_performance, save_metrics
from churn.prediction_log import get_engine, load_logged_inputs

log = logging.getLogger("churn.monitor")

INTERVAL_SECONDS = int(os.getenv("MONITOR_INTERVAL", "60"))
WINDOW_MINUTES = int(os.getenv("MONITOR_WINDOW_MINUTES", "10"))
COOLDOWN_MINUTES = int(os.getenv("RETRAIN_COOLDOWN_MINUTES", "30"))
PORT = int(os.getenv("MONITOR_PORT", "8001"))

DRIFT_SHARE_GAUGE = Gauge("churn_drift_share", "Share of input columns that drifted (0-1)")
DRIFT_DETECTED = Gauge("churn_drift_detected", "1 if the last check detected data drift")
ROWS_CHECKED = Gauge("churn_drift_rows_checked", "Predictions in the last drift check window")
MODEL_METRIC = Gauge(
    "churn_model_performance", "Model performance on labeled predictions", ["metric"]
)
RETRAINS = Counter("churn_retrains_total", "Retraining runs started because of drift")
RETRAIN_FAILURES = Counter("churn_retrain_failures_total", "Retraining runs that failed")
LAST_CHECK = Gauge("churn_monitor_last_check_timestamp", "Unix time of the last check")


def retrain_with_prefect(drift_share: float) -> bool:
    """Run the Prefect retraining flow (imported lazily: Prefect is slow to import)."""
    from training_flow import retrain_on_drift  # flows/ is on PYTHONPATH

    return bool(retrain_on_drift(drift_share=drift_share, threshold=DRIFT_SHARE))


class Monitor:
    """Keeps the time of the last retrain so drift does not retrain on every check."""

    def __init__(
        self,
        engine,
        reference: pd.DataFrame,
        retrain: Callable[[float], bool] = retrain_with_prefect,
        window_minutes: int = WINDOW_MINUTES,
        cooldown_minutes: int = COOLDOWN_MINUTES,
    ):
        self.engine = engine
        self.reference = reference
        self.retrain = retrain
        self.window = timedelta(minutes=window_minutes)
        self.cooldown = timedelta(minutes=cooldown_minutes)
        self.last_retrain: datetime | None = None

    def _cooling_down(self, now: datetime) -> bool:
        return self.last_retrain is not None and now - self.last_retrain < self.cooldown

    def check_once(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        since = now - self.window
        current = load_logged_inputs(self.engine, since=since)

        summary = run_drift(self.reference, current)
        summary.update(run_performance(current))
        summary["retrain_triggered"] = False

        if summary["drift_detected"]:
            if self._cooling_down(now):
                log.info("Drift detected, but last retrain was at %s; waiting", self.last_retrain)
            else:
                self.last_retrain = now
                summary["retrain_triggered"] = True
                RETRAINS.inc()
                log.warning("Drift share %.3f: starting retraining", summary["share_drifted"])
                try:
                    self.retrain(summary["share_drifted"])
                except Exception:  # keep monitoring even if one training run fails
                    RETRAIN_FAILURES.inc()
                    log.exception("Retraining failed")

        save_metrics(self.engine, summary, window_start=since)
        _update_gauges(summary)
        log.info(
            "rows=%d drift_share=%.3f drift=%s labeled=%d retrain=%s",
            summary["n_current"], summary["share_drifted"], summary["drift_detected"],
            summary.get("n_labeled", 0), summary["retrain_triggered"],
        )
        return summary


def _update_gauges(summary: dict) -> None:
    DRIFT_SHARE_GAUGE.set(summary["share_drifted"])
    DRIFT_DETECTED.set(1 if summary["drift_detected"] else 0)
    ROWS_CHECKED.set(summary["n_current"])
    for name in ("accuracy", "precision_score", "recall", "f1"):
        if summary.get(name) is not None:
            MODEL_METRIC.labels(metric=name).set(summary[name])
    LAST_CHECK.set(time.time())


def _wait_for_reference() -> pd.DataFrame:
    """The training CSV may not be downloaded yet when the container starts
    (make data / scripts/download_data.py). Wait for it instead of crashing."""
    while True:
        try:
            return reference_data()
        except FileNotFoundError as exc:
            log.warning("No training data yet (%s); retrying in %ds", exc, INTERVAL_SECONDS)
            time.sleep(INTERVAL_SECONDS)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    engine = get_engine()
    if engine is None:
        raise SystemExit("Set DATABASE_URL to the Postgres database with the predictions table")

    start_http_server(PORT)
    log.info("Prometheus metrics on :%d/metrics", PORT)
    monitor = Monitor(engine, _wait_for_reference())
    while True:
        try:
            monitor.check_once()
        except Exception:  # e.g. Postgres restarting; try again next round
            log.exception("Monitoring check failed")
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
