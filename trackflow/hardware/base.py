"""Abstract base class for hardware detectors.

New accelerator backends (AMD ROCm, Intel GPUs, Apple Silicon MPS) are
added by subclassing :class:`AbstractHardwareDetector` and registering an
instance in ``GlobalRegistry.hardware_detectors`` -- no core changes
required.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class AbstractHardwareDetector(ABC):
    """Interface every hardware detector plugin must implement."""

    priority: int = 0

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this detector's hardware/tooling is present."""
        raise NotImplementedError

    @abstractmethod
    def detect(self) -> list[Any]:
        """Return a list of detected device info objects (e.g. GpuInfo)."""
        raise NotImplementedError

    def supports(self, obj: Any) -> bool:
        """Registry compatibility hook; hardware detectors match by capability, not object."""
        return False