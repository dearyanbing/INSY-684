"""Prefect flows for validating data and training/retraining the churn model.

Run a normal training flow with ``python flows/training_flow.py``. A monitoring
job can call ``retrain_on_drift(drift_share=...)`` with the share reported by
Evidently; retraining only runs when that value meets the configured threshold.
"""
import sys
from pathlib import Path

import pandas as pd
from prefect import flow, get_run_logger, task

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn import train  # noqa: E402
from churn.config import (  # noqa: E402
    DRIFT_SHARE_THRESHOLD,
    RAW_DATA_PATH,
)
from churn.data import clean, load_raw  # noqa: E402
from churn.validation import drift_requires_retraining, validate_dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_data  # noqa: E402


@task(retries=2, retry_delay_seconds=10)
def get_data() -> Path:
    """Download the CSV if we don't have it yet (retries cover network errors)."""
    download_data.main()
    return RAW_DATA_PATH


@task
def load_and_clean(path: Path) -> pd.DataFrame:
    return clean(load_raw(path))


@task
def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the cleaned training data and log a compact summary."""
    logger = get_run_logger()
    summary = validate_dataset(df)
    logger.info(
        "Validated %d rows; churn rate %.1f%%; numeric ranges: %s",
        summary["rows"],
        100 * summary["churn_rate"],
        summary["numeric_ranges"],
    )
    return df


@task
def train_and_register(df: pd.DataFrame) -> None:
    """Trains the candidate models, logs them to MLflow and sets @champion.
    Reuses churn.train so the flow and the plain script always do the same thing."""
    train.main(cleaned_data=df)


def _run_training_pipeline() -> None:
    path = get_data()
    df = load_and_clean(path)
    validated_data = validate_data(df)
    train_and_register(validated_data)


@flow(name="telco-churn-training")
def training_flow() -> None:
    """Download, validate, train, log experiments, and register @champion."""
    _run_training_pipeline()


@flow(name="telco-churn-drift-retraining")
def retrain_on_drift(
    drift_share: float, threshold: float = DRIFT_SHARE_THRESHOLD
) -> bool:
    """Retrain only when the monitoring-reported drift share reaches threshold.

    The monitoring workflow should pass Evidently's drift share (a value from 0
    to 1). The default threshold of 0.3 follows Evidently's common dataset-drift
    rule of thumb; production teams should tune it against their data and costs.
    """
    should_retrain = drift_requires_retraining(drift_share, threshold)
    logger = get_run_logger()
    if not should_retrain:
        logger.info(
            "Skipping retraining: drift share %.3f is below threshold %.3f",
            drift_share,
            threshold,
        )
        return False

    logger.warning(
        "Drift share %.3f reached threshold %.3f; starting retraining",
        drift_share,
        threshold,
    )
    _run_training_pipeline()
    return True


if __name__ == "__main__":
    training_flow()
