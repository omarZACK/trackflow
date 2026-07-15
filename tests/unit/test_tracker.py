"""Integration-style unit tests for trackflow.core.tracker.ExperimentTracker."""

from __future__ import annotations

import pytest

from trackflow.core.exceptions import RunNotActiveError
from trackflow.core.tracker import ExperimentTracker


def test_tracker_initializes_with_defaults(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    assert tracker.config.experiment_name == "Unit Test Experiment"
    assert tracker.active_run is None


def test_log_metric_without_active_run_raises(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    with pytest.raises(RunNotActiveError):
        tracker.log_metric("RMSE", 1.23)


def test_full_run_lifecycle_logs_params_and_metrics(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )

    with tracker.start_run(run_name="run-1") as run:
        tracker.log_params({"lr": 0.01, "batch_size": 32})
        tracker.log_metric("RMSE", 2.5)
        tracker.log_metrics({"MAE": 1.1, "R2": 0.9})

    assert run.status == "FINISHED"
    assert run.run_id is not None


def test_run_marked_failed_on_exception(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )

    with pytest.raises(ValueError):
        with tracker.start_run() as run:
            raise ValueError("boom")

    assert run.status == "FAILED"