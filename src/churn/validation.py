"""Training-data and drift-signal validation for the Telco churn project."""
import math

import numpy as np
import pandas as pd

from churn.config import (
    DRIFT_SHARE_THRESHOLD,
    FEATURE_COLS,
    NUMERIC_COLS,
    TARGET_COL,
)


_NUMERIC_BOUNDS = {
    "tenure": (0, 72),
    "MonthlyCharges": (0, 1000),
    "TotalCharges": (0, 100_000),
    "SeniorCitizen": (0, 1),
}


def validate_dataset(df: pd.DataFrame) -> dict:
    """Validate the cleaned Telco data without modifying it.

    Raises:
        TypeError: If the input is not a pandas DataFrame.
        ValueError: If the schema, values, or target distribution are invalid.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Training data must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Dataset is empty")

    required = FEATURE_COLS + [TARGET_COL]
    missing_columns = sorted(set(required) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    missing_counts = df[required].isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    if not missing_counts.empty:
        raise ValueError(
            f"Missing values in required columns: {missing_counts.to_dict()}"
        )

    numeric_ranges = {}
    for column in NUMERIC_COLS:
        values = df[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f"Column {column!r} must contain numeric values")
        numeric_values = values.to_numpy(dtype=float)
        if not np.isfinite(numeric_values).all():
            raise ValueError(f"Column {column!r} contains non-finite values")

        minimum, maximum = _NUMERIC_BOUNDS[column]
        actual_min, actual_max = float(values.min()), float(values.max())
        if actual_min < minimum or actual_max > maximum:
            raise ValueError(
                f"Column {column!r} must be in [{minimum}, {maximum}]; "
                f"observed [{actual_min}, {actual_max}]"
            )
        numeric_ranges[column] = (actual_min, actual_max)

    for column in FEATURE_COLS:
        if column not in NUMERIC_COLS:
            non_strings = ~df[column].map(lambda value: isinstance(value, str))
            if non_strings.any():
                raise ValueError(f"Column {column!r} must contain string categories")
            if df[column].str.strip().eq("").any():
                raise ValueError(f"Column {column!r} contains empty categories")

    target = df[TARGET_COL]
    if not pd.api.types.is_numeric_dtype(target) or not target.isin([0, 1]).all():
        raise ValueError(f"{TARGET_COL!r} must contain only numeric 0/1 values")
    if target.nunique() != 2:
        raise ValueError("Training data must contain both churn classes (0 and 1)")

    churn_rate = float(target.mean())
    if not 0.01 <= churn_rate <= 0.99:
        raise ValueError(
            f"Churn rate {churn_rate:.3f} is outside the expected range [0.01, 0.99]"
        )

    return {
        "rows": len(df),
        "churn_rate": churn_rate,
        "numeric_ranges": numeric_ranges,
    }


def drift_requires_retraining(
    drift_share: float, threshold: float = DRIFT_SHARE_THRESHOLD
) -> bool:
    """Return whether an Evidently drift share crosses the configured threshold."""
    try:
        drift_share = float(drift_share)
        threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Drift share and threshold must be numeric") from exc

    if not math.isfinite(drift_share) or not 0 <= drift_share <= 1:
        raise ValueError("Drift share must be a finite value between 0 and 1")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Drift threshold must be a finite value between 0 and 1")
    return drift_share >= threshold
