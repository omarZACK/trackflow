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


def test_log_epoch_logs_metrics_and_fires_callback(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    events: list[int] = []

    class _Recorder:
        priority = 0

        def on_epoch_end(self, tracker, epoch, logs):
            events.append(epoch)

        def on_run_start(self, tracker):
            pass

        def on_run_end(self, tracker, status):
            pass

        def on_step_end(self, tracker, step, logs):
            pass

    tracker.add_callback(_Recorder())

    with tracker.start_run():
        tracker.log_epoch(2, {"loss": 0.5})

    assert events == [2]


def test_log_step_logs_metrics_and_fires_callback(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    events: list[int] = []

    class _Recorder:
        priority = 0

        def on_step_end(self, tracker, step, logs):
            events.append(step)

        def on_run_start(self, tracker):
            pass

        def on_run_end(self, tracker, status):
            pass

        def on_epoch_end(self, tracker, epoch, logs):
            pass

    tracker.add_callback(_Recorder())

    with tracker.start_run():
        tracker.log_step(7, {"acc": 0.9})

    assert events == [7]

def test_log_epoch_without_active_run_raises(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    with pytest.raises(RunNotActiveError):
        tracker.log_epoch(0, {"loss": 0.1})


def test_log_artifact_delegates_to_file_logger(tmp_tracking_uri: str, tmp_path) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    file_path = tmp_path / "results.csv"
    file_path.write_text("a,b\n1,2")

    with tracker.start_run():
        tracker.log_artifact(str(file_path))


def test_log_artifact_without_active_run_raises(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    with pytest.raises(RunNotActiveError):
        tracker.log_artifact("/tmp/whatever.txt")


def test_log_classification_report_without_active_run_raises(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    with pytest.raises(RunNotActiveError):
        tracker.log_classification_report({"accuracy": 0.9})


def test_log_classification_report_logs_flattened_metrics(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    report = {"0": {"precision": 0.8, "recall": 0.7, "f1-score": 0.75, "support": 10}, "accuracy": 0.85}

    with tracker.start_run():
        tracker.log_classification_report(report)


def test_add_callback_registers_with_dispatcher(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    before = len(tracker._callback_dispatcher)

    class _NoOpCallback:
        priority = 0

        def on_run_start(self, tracker):
            pass

        def on_run_end(self, tracker, status):
            pass

        def on_epoch_end(self, tracker, epoch, logs):
            pass

        def on_step_end(self, tracker, step, logs):
            pass

    tracker.add_callback(_NoOpCallback())
    assert len(tracker._callback_dispatcher) == before + 1


def test_watch_without_active_run_raises(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    with pytest.raises(RunNotActiveError):
        tracker.watch(object())


def test_watch_logs_warning_for_unsupported_model(tmp_tracking_uri: str, caplog) -> None:
    import logging

    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )

    with tracker.start_run():
        with caplog.at_level(logging.WARNING, logger="trackflow.tracker"):
            tracker.watch(object())

    assert "No framework adapter found" in caplog.text


def test_watch_delegates_to_matching_adapter(tmp_tracking_uri: str) -> None:
    from unittest.mock import MagicMock, patch

    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    fake_adapter = MagicMock()
    fake_adapter.supports.return_value = True

    with tracker.start_run():
        with patch.object(tracker.registry.frameworks, "resolve", return_value=fake_adapter):
            model = object()
            tracker.watch(model)

    fake_adapter.attach.assert_called_once_with(model, tracker)


def test_set_tags_without_active_run_raises(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    with pytest.raises(RunNotActiveError):
        tracker.set_tags({"env": "prod"})


def test_set_tags_with_active_run(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    with tracker.start_run():
        tracker.set_tags({"env": "prod"})


def test_log_model_without_active_run_raises(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    with pytest.raises(RunNotActiveError):
        tracker.log_model(object())


def test_repr_includes_experiment_name_and_uri(tmp_tracking_uri: str) -> None:
    tracker = ExperimentTracker(
        experiment_name="Unit Test Experiment",
        tracking_uri=tmp_tracking_uri,
    )
    text = repr(tracker)
    assert "Unit Test Experiment" in text
    assert tmp_tracking_uri in text