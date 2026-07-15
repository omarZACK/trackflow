"""Abstract base class for framework adapters used by ``tracker.watch()``.

Adapters wire up framework-specific auto-instrumentation (e.g. registering
a Lightning/Keras callback, hooking into a training loop) so users get
automatic metric/param logging without writing MLflow-specific code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class AbstractFrameworkAdapter(ABC):
    """Interface every framework adapter plugin must implement."""

    priority: int = 0
    framework_name: str = "unknown"

    @abstractmethod
    def supports(self, model: Any) -> bool:
        """Return True if this adapter knows how to instrument ``model``."""
        raise NotImplementedError

    @abstractmethod
    def attach(self, model: Any, tracker: Any) -> None:
        """Attach auto-instrumentation hooks to ``model`` for ``tracker``."""
        raise NotImplementedError