"""Unit tests for trackflow.metrics.metric_logger."""

from __future__ import annotations

from unittest.mock import MagicMock

from trackflow.metrics.metric_logger import (
    log_classification_report,
    log_metrics_with_prefix,
)


def test_log_metrics_with_prefix_prefixes_all_keys() -> None:
    backend = MagicMock()
    log_metrics_with_prefix(backend, {"accuracy": 0.9, "loss": 0.1}, prefix="val_")

    backend.log_metrics.assert_called_once()
    args, kwargs = backend.log_metrics.call_args
    assert args[0] == {"val_accuracy": 0.9, "val_loss": 0.1}


def test_log_classification_report_flattens_nested_dict() -> None:
    backend = MagicMock()
    report = {
        "0": {"precision": 0.8, "recall": 0.7, "f1-score": 0.75, "support": 100},
        "accuracy": 0.85,
    }
    log_classification_report(backend, report)

    backend.log_metrics.assert_called_once()
    args, kwargs = backend.log_metrics.call_args
    flat = args[0]
    assert flat["0.precision"] == 0.8
    assert flat["accuracy"] == 0.85


def test_log_classification_report_skips_non_numeric_values() -> None:
    backend = MagicMock()
    report = {"label": "not_a_number"}
    log_classification_report(backend, report)
    backend.log_metrics.assert_not_called()