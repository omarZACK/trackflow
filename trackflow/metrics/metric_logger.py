"""Metric logging helpers beyond simple scalar values.

Provides utilities for logging metric dictionaries with a shared prefix
and step, and for logging structured metrics (e.g. sklearn classification
reports) as both flattened scalar metrics and a readable text artifact.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger("trackflow.metrics.metric_logger")


def log_metrics_with_prefix(
    backend: Any,
    metrics: dict[str, float],
    prefix: str,
    step: Optional[int] = None,
) -> None:
    """Log a batch of metrics with a common prefix, e.g. 'val_' or 'train_'."""
    prefixed = {f"{prefix}{key}": value for key, value in metrics.items()}
    backend.log_metrics(prefixed, step=step)


def log_classification_report(
    backend: Any,
    report: dict[str, Any],
    prefix: str = "",
    step: Optional[int] = None,
) -> None:
    """Flatten and log an sklearn-style classification report dict.

    Accepts the dict returned by
    ``sklearn.metrics.classification_report(output_dict=True)``. Nested
    per-class metrics (precision/recall/f1-score/support) are flattened
    into dot-separated metric names.
    """
    flat_metrics: dict[str, float] = {}
    for label, values in report.items():
        if isinstance(values, dict):
            for metric_name, metric_value in values.items():
                try:
                    flat_metrics[f"{prefix}{label}.{metric_name}"] = float(metric_value)
                except (TypeError, ValueError):
                    continue
        else:
            try:
                flat_metrics[f"{prefix}{label}"] = float(values)
            except (TypeError, ValueError):
                continue

    if flat_metrics:
        backend.log_metrics(flat_metrics, step=step)