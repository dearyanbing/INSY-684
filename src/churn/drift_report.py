"""Evidently data-drift report: are the customers we score now different from the
customers the model was trained on?

    reference = training set (what the model learned from)
    current   = inputs logged in the `predictions` table (what the API sees now)

Evidently runs a statistical test per column (K-S for numbers, chi-square/Z-test for
categories; distance metrics on large samples) and flags the columns that changed.
If too many columns drift, `drift_detected` is True, which is the signal for the
Prefect flow to retrain.

It also measures model performance (accuracy, precision, recall, F1) with Evidently
on the logged predictions whose real outcome is known (`actual_churn`, filled
through the API's POST /feedback).

Results are saved to the `drift_metrics` table (monitoring/schema.sql), which the
Grafana drift panels read. churn.monitor runs this every few minutes.

Usage:
    DATABASE_URL=postgresql://churn:churn@localhost:5433/churn \
        python -m churn.drift_report --since 2026-12-01 --save
    python -m churn.drift_report --current-csv some_new_customers.csv
    add --fail-on-drift to exit with code 1 when drift is detected
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Engine,
    Float,
    Integer,
    MetaData,
    Table,
    Text,
    func,
    insert,
    select,
)

from churn.config import DECISION_THRESHOLD, FEATURE_COLS, PROJECT_ROOT
from churn.data import clean, load_raw, split

# Retrain if at least this share of input columns drifted (Evidently's default is 0.5;
# we are stricter because a few key columns like Contract or tenure matter a lot)
DRIFT_SHARE = 0.3
MIN_ROWS = 30  # below this the statistical tests are not meaningful
REPORTS_DIR = PROJECT_ROOT / "reports"

# Python mirror of the drift_metrics table in monitoring/schema.sql (same idea as
# prediction_log.predictions): lets us insert/read it, and create it in SQLite tests.
metadata = MetaData()
drift_metrics = Table(
    "drift_metrics",
    metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True),
    Column("computed_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("window_start", DateTime(timezone=True)),
    Column("n_current", Integer, nullable=False),
    Column("share_drifted", Float, nullable=False),
    Column("drift_detected", Boolean, nullable=False),
    Column("drifted_columns", Text),
    Column("n_labeled", Integer, nullable=False, default=0),
    Column("accuracy", Float),
    Column("precision_score", Float),
    Column("recall", Float),
    Column("f1", Float),
    Column("retrain_triggered", Boolean, nullable=False, default=False),
)

# Evidently metric name (before the "(...)" parameters) -> drift_metrics column
PERFORMANCE_METRICS = {
    "Accuracy": "accuracy",
    "Precision": "precision_score",
    "Recall": "recall",
    "F1Score": "f1",
}


def reference_data() -> pd.DataFrame:
    """The training split, exactly as the model saw it."""
    X_train, _, _, _ = split(clean(load_raw()))
    return X_train


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURE_COLS].copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce").fillna(0.0)
    return out.reset_index(drop=True)


def _is_drifted(value: float, method: str, threshold: float) -> bool:
    # p-value tests: drift when p < threshold; distance metrics: drift when distance > threshold
    return value < threshold if "p_value" in method else value > threshold


def run_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    out_html: str | Path | None = None,
    drift_share: float = DRIFT_SHARE,
) -> dict:
    """Compare current vs reference. Returns a small summary; optionally saves the
    full Evidently HTML report."""
    summary = {
        "n_reference": len(reference),
        "n_current": len(current),
        "drifted_columns": [],
        "share_drifted": 0.0,
        "drift_detected": False,
    }
    if len(current) < MIN_ROWS:
        summary["note"] = f"only {len(current)} rows; need at least {MIN_ROWS}"
        return summary

    from evidently import Report  # heavy import, only when needed
    from evidently.presets import DataDriftPreset

    snapshot = Report([DataDriftPreset()]).run(
        current_data=_prepare(current), reference_data=_prepare(reference)
    )
    if out_html:
        Path(out_html).parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(out_html))
        summary["report"] = str(out_html)

    for m in snapshot.dict()["metrics"]:
        cfg = m.get("config", {})
        if m["metric_name"].startswith("ValueDrift") and "column" in cfg:
            if _is_drifted(m["value"], cfg.get("method", ""), cfg["threshold"]):
                summary["drifted_columns"].append(cfg["column"])

    summary["share_drifted"] = round(len(summary["drifted_columns"]) / len(FEATURE_COLS), 3)
    summary["drift_detected"] = summary["share_drifted"] >= drift_share
    return summary


def run_performance(logged: pd.DataFrame, threshold: float = DECISION_THRESHOLD) -> dict:
    """Model performance on logged predictions whose real outcome is known.

    `logged` is what prediction_log.load_logged_inputs returns: it has
    churn_probability and actual_churn (NULL until POST /feedback fills it).
    A prediction counts as "churn" when its probability is >= the API's threshold,
    so these are the numbers for the decisions the API really made.
    """
    labeled = logged.dropna(subset=["actual_churn"]) if "actual_churn" in logged else logged[:0]
    out = {"n_labeled": len(labeled)}
    if len(labeled) < MIN_ROWS:
        return out

    from evidently import BinaryClassification, DataDefinition, Dataset, Report
    from evidently.presets import ClassificationPreset

    df = pd.DataFrame({
        "target": labeled["actual_churn"].astype(bool).astype(int).to_numpy(),
        "prediction": (labeled["churn_probability"].to_numpy() >= threshold).astype(int),
    })
    definition = DataDefinition(
        classification=[BinaryClassification(target="target", prediction_labels="prediction")]
    )
    snapshot = Report([ClassificationPreset()]).run(
        Dataset.from_pandas(df, data_definition=definition), None
    )
    for m in snapshot.dict()["metrics"]:
        name = m["metric_name"].split("(")[0]  # e.g. "Recall(classification_name=...)"
        if name in PERFORMANCE_METRICS and isinstance(m["value"], (int, float)):
            out[PERFORMANCE_METRICS[name]] = round(float(m["value"]), 4)
    return out


def create_table(engine: Engine) -> None:
    """Create drift_metrics if it doesn't exist (tests and local runs; Postgres
    gets it from schema.sql)."""
    metadata.create_all(engine)


def save_metrics(engine: Engine, summary: dict, window_start=None) -> None:
    """Store one monitoring check (drift + performance summary) in drift_metrics."""
    row = {
        "window_start": pd.Timestamp(window_start).to_pydatetime() if window_start else None,
        "n_current": int(summary.get("n_current", 0)),
        "share_drifted": float(summary.get("share_drifted", 0.0)),
        "drift_detected": bool(summary.get("drift_detected", False)),
        "drifted_columns": ",".join(summary.get("drifted_columns", [])) or None,
        "n_labeled": int(summary.get("n_labeled", 0)),
        "retrain_triggered": bool(summary.get("retrain_triggered", False)),
    }
    for col in PERFORMANCE_METRICS.values():
        row[col] = summary.get(col)
    with engine.begin() as conn:
        conn.execute(insert(drift_metrics), [row])


def load_metrics(engine: Engine) -> pd.DataFrame:
    """All stored checks, oldest first."""
    with engine.connect() as conn:
        return pd.read_sql(select(drift_metrics).order_by(drift_metrics.c.id), conn)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--since", help="only predictions logged on/after this date (DB mode)")
    src.add_argument("--current-csv", help="compare a CSV of customers instead of the DB")
    ap.add_argument("--model-version", help="only predictions from this model version")
    ap.add_argument("--out", default=str(REPORTS_DIR / "drift_report.html"))
    ap.add_argument("--fail-on-drift", action="store_true", help="exit 1 if drift detected")
    ap.add_argument("--save", action="store_true",
                    help="store the result in the drift_metrics table (DB mode)")
    args = ap.parse_args(argv)

    engine = None
    if args.current_csv:
        current = pd.read_csv(args.current_csv)
    else:
        from churn.prediction_log import get_engine, load_logged_inputs

        engine = get_engine()
        if engine is None:
            ap.error("set DATABASE_URL or use --current-csv")
        current = load_logged_inputs(engine, since=args.since, model_version=args.model_version)

    summary = run_drift(reference_data(), current, out_html=args.out)
    if engine is not None:
        summary.update(run_performance(current))
        if args.save:
            save_metrics(engine, summary, window_start=args.since)
    print(json.dumps(summary, indent=2))
    if args.fail_on_drift and summary["drift_detected"]:
        sys.exit(1)
    return summary


if __name__ == "__main__":
    main()
