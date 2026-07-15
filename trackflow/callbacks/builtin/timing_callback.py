"""Built-in callback that logs step/epoch durations as metrics."""

from __future__ import annotations

import time
from typing import Any

from trackflow.callbacks.base import AbstractCallback


class TimingCallback(AbstractCallback):
    """Logs wall-clock duration between consecutive epoch/step boundaries.

    Duration is measured lazily: the first call to ``on_epoch_end`` or
    ``on_step_end`` only records a timestamp (no metric logged yet), since
    there is no prior boundary to measure against.
    """

    priority = 0

    def __init__(self) -> None:
        self._last_epoch_time: float | None = None
        self._last_step_time: float | None = None

    def on_run_start(self, tracker: Any) -> None:
        self._last_epoch_time = time.time()
        self._last_step_time = time.time()

    def on_epoch_end(self, tracker: Any, epoch: int, logs: dict[str, Any]) -> None:
        now = time.time()
        if self._last_epoch_time is not None:
            tracker.log_metric("trackflow.epoch_duration_seconds", now - self._last_epoch_time, step=epoch)
        self._last_epoch_time = now

    def on_step_end(self, tracker: Any, step: int, logs: dict[str, Any]) -> None:
        now = time.time()
        if self._last_step_time is not None:
            tracker.log_metric("trackflow.step_duration_seconds", now - self._last_step_time, step=step)
        self._last_step_time = now