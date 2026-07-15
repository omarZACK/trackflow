"""Unit tests for trackflow.callbacks.builtin.logging_callback.LoggingCallback."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

from trackflow.callbacks.builtin.logging_callback import LoggingCallback


def test_on_run_start_logs_run_id(caplog) -> None:
    tracker = MagicMock()
    tracker.active_run.run_id = "run-123"
    callback = LoggingCallback()

    with caplog.at_level(logging.INFO, logger="trackflow.callbacks.logging_callback"):
        callback.on_run_start(tracker)

    assert "run-123" in caplog.text


def test_on_run_end_logs_status(caplog) -> None:
    tracker = MagicMock()
    tracker.active_run.run_id = "run-123"
    callback = LoggingCallback()

    with caplog.at_level(logging.INFO, logger="trackflow.callbacks.logging_callback"):
        callback.on_run_end(tracker, "FINISHED")

    assert "FINISHED" in caplog.text
    assert "run-123" in caplog.text


def test_on_epoch_end_logs_epoch_and_logs(caplog) -> None:
    tracker = MagicMock()
    callback = LoggingCallback()

    with caplog.at_level(logging.INFO, logger="trackflow.callbacks.logging_callback"):
        callback.on_epoch_end(tracker, 3, {"loss": 0.1})

    assert "3" in caplog.text
    assert "loss" in caplog.text


def test_on_step_end_logs_at_debug_level(caplog) -> None:
    tracker = MagicMock()
    callback = LoggingCallback()

    with caplog.at_level(logging.DEBUG, logger="trackflow.callbacks.logging_callback"):
        callback.on_step_end(tracker, 5, {"acc": 0.9})

    assert "5" in caplog.text
    assert "acc" in caplog.text


def test_priority_is_negative_to_run_last() -> None:
    assert LoggingCallback().priority < 0


def test_on_run_start_handles_missing_run_id_gracefully(caplog) -> None:
    tracker = MagicMock()
    tracker.active_run = None
    callback = LoggingCallback()

    with caplog.at_level(logging.INFO, logger="trackflow.callbacks.logging_callback"):
        callback.on_run_start(tracker)

    assert "None" in caplog.text