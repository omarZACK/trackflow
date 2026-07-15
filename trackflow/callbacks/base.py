"""Abstract base class for training callbacks.

Callbacks hook into the training lifecycle (run start/end, epoch/step
boundaries) to perform side effects like logging, timing, or early
stopping signals -- without coupling the tracker core to any specific
callback's logic.
"""

from __future__ import annotations

from abc import ABC
from typing import Any


class AbstractCallback(ABC):
    """Base class for trackflow callbacks.

    All hook methods are no-ops by default so subclasses only need to
    override the events they care about. Every hook receives the active
    :class:`~trackflow.core.tracker.ExperimentTracker` so callbacks can
    call ``tracker.log_metric()`` etc. directly.
    """

    priority: int = 0

    def on_run_start(self, tracker: Any) -> None:
        """Called once, right after a run starts (after auto-instrumentation)."""

    def on_run_end(self, tracker: Any, status: str) -> None:
        """Called once, right before a run ends. ``status`` is 'FINISHED' or 'FAILED'."""

    def on_step_end(self, tracker: Any, step: int, logs: dict[str, Any]) -> None:
        """Called after each training step/batch, if the caller invokes it."""

    def on_epoch_end(self, tracker: Any, epoch: int, logs: dict[str, Any]) -> None:
        """Called after each epoch, if the caller invokes it."""