"""Monitoring loop: drift is stored in drift_metrics and triggers retraining once."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from churn import drift_report, prediction_log
from churn.data import clean
from churn.monitor import Monitor


@pytest.fixture
def engine(tmp_path):
    eng = prediction_log.get_engine(f"sqlite:///{tmp_path / 'monitor.db'}")
    prediction_log.create_table(eng)
    drift_report.create_table(eng)
    return eng


@pytest.fixture
def reference(raw_df):
    return clean(raw_df)


def _log(engine, customers):
    scores = np.full(len(customers), 0.3)
    assert prediction_log.log_predictions(engine, customers, scores, model_version="1") > 0


def _drifted(reference):
    """New customer wave: short tenure, month-to-month, fiber, e-check (as the simulator)."""
    current = reference.sample(200, replace=True, random_state=1).reset_index(drop=True)
    rng = np.random.default_rng(0)
    current["tenure"] = rng.integers(0, 6, len(current))
    current["TotalCharges"] = current["tenure"] * current["MonthlyCharges"]
    current["Contract"] = "Month-to-month"
    current["InternetService"] = "Fiber optic"
    current["PaymentMethod"] = "Electronic check"
    current["PaperlessBilling"] = "Yes"
    current["MonthlyCharges"] = current["MonthlyCharges"] + 30
    return current


class FakeRetrain:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, drift_share):
        self.calls.append(drift_share)
        if self.fail:
            raise RuntimeError("MLflow is down")
        return True


def _monitor(engine, reference, retrain):
    # a long window so the rows logged just now are always inside it
    return Monitor(engine, reference, retrain=retrain, window_minutes=60, cooldown_minutes=30)


def test_drift_triggers_retraining_and_is_saved(engine, reference):
    _log(engine, _drifted(reference))
    retrain = FakeRetrain()

    summary = _monitor(engine, reference, retrain).check_once()

    assert summary["drift_detected"] and summary["retrain_triggered"]
    assert retrain.calls == [summary["share_drifted"]]
    saved = drift_report.load_metrics(engine)
    assert len(saved) == 1
    assert bool(saved.loc[0, "retrain_triggered"]) and bool(saved.loc[0, "drift_detected"])


def test_no_drift_no_retraining(engine, reference):
    _log(engine, reference.sample(200, replace=True, random_state=2))
    retrain = FakeRetrain()

    summary = _monitor(engine, reference, retrain).check_once()

    assert not summary["drift_detected"] and not summary["retrain_triggered"]
    assert retrain.calls == []
    assert len(drift_report.load_metrics(engine)) == 1


def test_cooldown_prevents_retraining_every_check(engine, reference):
    _log(engine, _drifted(reference))
    retrain = FakeRetrain()
    monitor = _monitor(engine, reference, retrain)
    now = datetime.now(timezone.utc)

    monitor.check_once(now=now)
    second = monitor.check_once(now=now + timedelta(minutes=5))   # still cooling down
    third = monitor.check_once(now=now + timedelta(minutes=31))   # cooldown over

    assert len(retrain.calls) == 2
    assert not second["retrain_triggered"] and third["retrain_triggered"]
    assert drift_report.load_metrics(engine)["retrain_triggered"].tolist() == [True, False, True]


def test_failed_retraining_does_not_stop_monitoring(engine, reference):
    _log(engine, _drifted(reference))

    summary = _monitor(engine, reference, FakeRetrain(fail=True)).check_once()

    assert summary["retrain_triggered"]
    assert len(drift_report.load_metrics(engine)) == 1


def test_empty_window_is_still_recorded(engine, reference):
    summary = _monitor(engine, reference, FakeRetrain()).check_once()
    assert summary["n_current"] == 0 and not summary["drift_detected"]
    assert len(drift_report.load_metrics(engine)) == 1
