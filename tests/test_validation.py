import numpy as np
import pandas as pd
import pytest

from churn.config import TARGET_COL
from churn.data import clean
from churn.validation import drift_requires_retraining, validate_dataset


def test_valid_cleaned_dataset_passes_validation(raw_df):
    cleaned = clean(raw_df)

    summary = validate_dataset(cleaned)

    assert summary["rows"] == len(cleaned)
    assert summary["churn_rate"] == pytest.approx(cleaned[TARGET_COL].mean())
    assert set(summary["numeric_ranges"]) == {
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SeniorCitizen",
    }


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda df: df.drop(columns=["Contract"]), "Missing required columns"),
        (lambda df: df.assign(tenure=73), r"tenure.*in \[0, 72\]"),
        (lambda df: df.assign(MonthlyCharges=np.inf), "non-finite"),
        (lambda df: df.assign(Partner=""), "empty categories"),
        (lambda df: df.assign(TotalCharges=np.nan), "Missing values"),
        (lambda df: df.assign(Churn=2), "only numeric 0/1"),
        (lambda df: df.assign(Churn=0), "both churn classes"),
    ],
)
def test_invalid_cleaned_dataset_fails_validation(raw_df, mutate, message):
    cleaned = mutate(clean(raw_df))

    with pytest.raises(ValueError, match=message):
        validate_dataset(cleaned)


def test_empty_dataset_fails_validation(raw_df):
    cleaned = clean(raw_df).iloc[0:0]

    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_dataset(cleaned)


def test_drift_at_threshold_triggers_retraining():
    assert drift_requires_retraining(0.3, threshold=0.3)
    assert not drift_requires_retraining(0.29, threshold=0.3)


@pytest.mark.parametrize("drift_share", [-0.01, 1.01, np.nan, np.inf])
def test_invalid_drift_share_is_rejected(drift_share):
    with pytest.raises(ValueError, match="Drift share"):
        drift_requires_retraining(drift_share)


def test_invalid_drift_threshold_is_rejected():
    with pytest.raises(ValueError, match="Drift threshold"):
        drift_requires_retraining(0.5, threshold=1.1)
