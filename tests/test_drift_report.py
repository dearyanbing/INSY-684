"""Drift report: no alarm on similar data, alarm on clearly shifted data."""
import numpy as np
import pandas as pd
import pytest

from churn.data import clean
from churn.drift_report import (
    create_table,
    load_metrics,
    run_drift,
    run_performance,
    save_metrics,
)
from churn.prediction_log import get_engine


@pytest.fixture
def reference(raw_df):
    return clean(raw_df)


def _resample(df, n=200, seed=1):
    return df.sample(n, replace=True, random_state=seed).reset_index(drop=True)


def test_similar_data_no_drift(reference):
    summary = run_drift(reference, _resample(reference))
    assert summary["drift_detected"] is False
    assert summary["share_drifted"] < 0.3


def test_price_hike_flags_monthly_charges(reference):
    current = _resample(reference)
    current["MonthlyCharges"] = current["MonthlyCharges"] * 1.5
    summary = run_drift(reference, current)
    assert "MonthlyCharges" in summary["drifted_columns"]


def test_new_customer_wave_detected(reference):
    """Marketing campaign: short tenure, month-to-month, fiber, e-check."""
    current = _resample(reference)
    rng = np.random.default_rng(0)
    current["tenure"] = rng.integers(0, 6, len(current))
    current["TotalCharges"] = current["tenure"] * current["MonthlyCharges"]
    current["Contract"] = "Month-to-month"
    current["InternetService"] = "Fiber optic"
    current["PaymentMethod"] = "Electronic check"
    current["PaperlessBilling"] = "Yes"
    current["MonthlyCharges"] = current["MonthlyCharges"] + 30
    summary = run_drift(reference, current)
    assert summary["drift_detected"] is True
    assert {"tenure", "Contract", "InternetService"} <= set(summary["drifted_columns"])


def test_too_few_rows_skips_check(reference):
    summary = run_drift(reference, reference.head(5))
    assert summary["drift_detected"] is False
    assert "note" in summary


def test_html_report_saved(reference, tmp_path):
    out = tmp_path / "drift.html"
    run_drift(reference, _resample(reference), out_html=out)
    assert out.exists() and out.stat().st_size > 0


def test_blank_total_charges_handled(reference):
    current = _resample(reference)
    current["TotalCharges"] = current["TotalCharges"].astype(object)
    current.loc[:4, "TotalCharges"] = " "
    run_drift(reference, pd.DataFrame(current))  # should not raise


def _logged(n=100, n_wrong=20, labeled=True):
    """Fake logged predictions: the first n_wrong are wrong, the rest right."""
    actual = np.array([True, False] * (n // 2))
    prob = np.where(actual, 0.9, 0.1)
    prob[:n_wrong] = 1 - prob[:n_wrong]  # flip -> wrong decision
    return pd.DataFrame({
        "churn_probability": prob,
        "actual_churn": pd.array(actual if labeled else [None] * n, dtype="boolean"),
    })


def test_performance_matches_known_accuracy():
    perf = run_performance(_logged(n=100, n_wrong=20))
    assert perf["n_labeled"] == 100
    assert perf["accuracy"] == pytest.approx(0.8)
    assert 0 <= perf["recall"] <= 1 and 0 <= perf["f1"] <= 1


def test_performance_needs_labels():
    perf = run_performance(_logged(labeled=False))
    assert perf == {"n_labeled": 0}  # nothing to measure until /feedback fills actual_churn


def test_metrics_saved_and_read_back(tmp_path, reference):
    engine = get_engine(f"sqlite:///{tmp_path / 'm.db'}")
    create_table(engine)
    summary = run_drift(reference, _resample(reference)) | run_performance(_logged())
    summary["retrain_triggered"] = True
    save_metrics(engine, summary, window_start="2026-12-01")

    stored = load_metrics(engine)
    assert len(stored) == 1
    row = stored.iloc[0]
    assert row["n_current"] == 200
    assert row["share_drifted"] == pytest.approx(summary["share_drifted"])
    assert row["accuracy"] == pytest.approx(0.8)
    assert bool(row["retrain_triggered"]) is True


def test_cli_saves_drift_and_performance_from_the_db(tmp_path, monkeypatch, raw_df, reference):
    """End to end on SQLite: logged + labelled predictions -> --save -> drift_metrics row."""
    import uuid

    from churn import drift_report
    from churn.config import FEATURE_COLS
    from churn.prediction_log import create_table as create_predictions
    from churn.prediction_log import label_prediction, log_predictions

    url = f"sqlite:///{tmp_path / 'm.db'}"
    engine = get_engine(url)
    create_predictions(engine)
    create_table(engine)
    customers = raw_df[FEATURE_COLS]
    for i in range(40):  # one /predict call per customer, then its real outcome
        rid = uuid.uuid4()
        log_predictions(engine, customers.iloc[[i]], [0.8], model_version="v1", request_id=rid)
        label_prediction(engine, rid, raw_df["Churn"].iloc[i] == "Yes")

    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setattr(drift_report, "reference_data", lambda: reference)
    summary = drift_report.main(["--save", "--out", str(tmp_path / "r.html")])

    assert summary["n_labeled"] == 40
    assert "recall" in summary  # every prediction is "churn", so recall is 1.0
    assert summary["recall"] == pytest.approx(1.0)
    assert len(load_metrics(engine)) == 1
