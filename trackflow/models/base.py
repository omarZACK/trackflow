"""Abstract base class for model loggers.

Each supported ML framework (sklearn, PyTorch, Transformers, XGBoost,
TensorFlow) has a corresponding logger that knows how to detect model
instances of its framework and log them via the matching MLflow flavor
module. New frameworks are added by subclassing and registering an
instance in ``GlobalRegistry.model_loggers`` -- no core changes required.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class AbstractModelLogger(ABC):
    """Interface every model logger plugin must implement."""

    priority: int = 0
    framework_name: str = "unknown"

    @abstractmethod
    def supports(self, model: Any) -> bool:
        """Return True if this logger knows how to handle ``model``."""
        raise NotImplementedError

    @abstractmethod
    def log(self, backend: Any, model: Any, artifact_path: str, **kwargs: Any) -> None:
        """Log ``model`` via the appropriate MLflow flavor module."""
        raise NotImplementedError