"""Abstract base class for artifact loggers.

Artifact loggers know how to persist a particular kind of Python object
(a plot, a dataframe, an arbitrary file) to disk and log it via the
MLflow backend. New artifact types are added by subclassing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class AbstractArtifactLogger(ABC):
    """Interface every artifact logger plugin must implement."""

    priority: int = 0
    artifact_type: str = "unknown"

    @abstractmethod
    def supports(self, obj: Any) -> bool:
        """Return True if this logger knows how to handle ``obj``."""
        raise NotImplementedError

    @abstractmethod
    def log(self, backend: Any, obj: Any, artifact_path: Optional[str], **kwargs: Any) -> None:
        """Persist ``obj`` and log it as an artifact via ``backend``."""
        raise NotImplementedError