"""Unit tests for trackflow.callbacks.builtin.timing_callback.TimingCallback."""

from __future__ import annotations

from unittest.mock import MagicMock

from trackflow.callbacks.builtin.timing_callback import TimingCallback


def test_first_epoch_end_does_not_log_before_run_start() -> None:
    tracker = MagicMock()
    callback = TimingCallback()
    callback.on_epoch_end(tracker, 0, {})
    tracker.log_metric.assert_not_called()


def test_epoch_end_logs_duration_after_run_start() -> None:
    tracker = MagicMock()
    callback = TimingCallback()
    callback.on_run_start(tracker)
    callback.on_epoch_end(tracker, 1, {})
    tracker.log_metric.assert_called_once()
    args, kwargs = tracker.log_metric.call_args
    assert args[0] == "trackflow.epoch_duration_seconds"
    assert kwargs["step"] == 1


def test_step_end_logs_duration_after_run_start() -> None:
    tracker = MagicMock()
    callback = TimingCallback()
    callback.on_run_start(tracker)
    callback.on_step_end(tracker, 5, {})
    tracker.log_metric.assert_called_once()
    args, kwargs = tracker.log_metric.call_args
    assert args[0] == "trackflow.step_duration_seconds"
    assert kwargs["step"] == 5