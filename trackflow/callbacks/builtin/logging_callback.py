"""Built-in callback that mirrors training logs to the Python logging module.

Useful for visibility in stdout/log files alongside MLflow, without any
extra configuration.
"""

from __future__ import annotations

import logging
from typing import Any

from trackflow.callbacks.base import AbstractCallback

logger = logging.getLogger("trackflow.callbacks.logging_callback")


class LoggingCallback(AbstractCallback):
    """Emits a log line for run/epoch/step lifecycle events."""

    priority = -10  # Run after other callbacks so logs reflect final state.

    def on_run_start(self, tracker: Any) -> None:
        run = tracker.active_run
        logger.info("Run started: run_id=%s", getattr(run, "run_id", None))

    def on_run_end(self, tracker: Any, status: str) -> None:
        run = tracker.active_run
        logger.info("Run ended: run_id=%s status=%s", getattr(run, "run_id", None), status)

    def on_epoch_end(self, tracker: Any, epoch: int, logs: dict[str, Any]) -> None:
        logger.info("Epoch %d finished: %s", epoch, logs)

    def on_step_end(self, tracker: Any, step: int, logs: dict[str, Any]) -> None:
        logger.debug("Step %d finished: %s", step, logs)