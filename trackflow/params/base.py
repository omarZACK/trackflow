"""Abstract base class for parameter extractors.

Each supported config source type (dict, dataclass, Pydantic model,
OmegaConf/Hydra config, argparse Namespace) has a corresponding extractor
that knows how to flatten it into a plain ``dict[str, Any]`` suitable for
``tracker.log_params()``. New source types are added by subclassing and
registering an instance -- no core changes required.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class AbstractParamExtractor(ABC):
    """Interface every parameter extractor plugin must implement."""

    priority: int = 0
    source_name: str = "unknown"

    @abstractmethod
    def supports(self, obj: Any) -> bool:
        """Return True if this extractor knows how to handle ``obj``."""
        raise NotImplementedError

    @abstractmethod
    def extract(self, obj: Any) -> dict[str, Any]:
        """Flatten ``obj`` into a plain, MLflow-loggable dict."""
        raise NotImplementedError