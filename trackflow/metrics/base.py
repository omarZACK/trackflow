"""Abstract base class for metric loggers.

Most metrics are simple floats logged via ``tracker.log_metric()``
directly. This base class exists for richer metric types (confusion
matrices, classification reports, curves) that need custom
serialization before being sent to MLflow.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class AbstractMetricLogger(ABC):
    """Interface every specialized metric logger plugin must implement."""

    priority: int = 0
    metric_type: str = "unknown"

    @abstractmethod
    def supports(self, obj: Any) -> bool:
        """Return True if this logger knows how to handle ``obj``."""
        raise NotImplementedError

    @abstractmethod
    def log(self, backend: Any, name: str, obj: Any, **kwargs: Any) -> None:
        """Log ``obj`` as a metric/artifact via ``backend``."""
        raise NotImplementedError