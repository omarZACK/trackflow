"""Dispatches lifecycle events to all registered callbacks.

The dispatcher is intentionally fault-tolerant: an exception raised by one
callback is logged and swallowed so it never interrupts training or
prevents other callbacks from running.
"""

from __future__ import annotations

import logging
from typing import Any

from trackflow.callbacks.base import AbstractCallback

logger = logging.getLogger("trackflow.callbacks.dispatcher")


class CallbackDispatcher:
    """Fans out lifecycle events to a list of callbacks, in priority order."""

    def __init__(self, callbacks: list[AbstractCallback] | None = None) -> None:
        self._callbacks: list[AbstractCallback] = sorted(
            callbacks or [], key=lambda c: c.priority, reverse=True
        )

    def add(self, callback: AbstractCallback) -> None:
        self._callbacks.append(callback)
        self._callbacks.sort(key=lambda c: c.priority, reverse=True)

    def remove(self, callback: AbstractCallback) -> None:
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def _dispatch(self, hook_name: str, *args: Any, **kwargs: Any) -> None:
        for callback in self._callbacks:
            try:
                hook = getattr(callback, hook_name)
                hook(*args, **kwargs)
            except Exception:
                logger.warning(
                    "Callback %s.%s raised an exception; continuing.",
                    type(callback).__name__,
                    hook_name,
                    exc_info=True,
                )

    def fire_run_start(self, tracker: Any) -> None:
        self._dispatch("on_run_start", tracker)

    def fire_run_end(self, tracker: Any, status: str) -> None:
        self._dispatch("on_run_end", tracker, status)

    def fire_step_end(self, tracker: Any, step: int, logs: dict[str, Any]) -> None:
        self._dispatch("on_step_end", tracker, step, logs)

    def fire_epoch_end(self, tracker: Any, epoch: int, logs: dict[str, Any]) -> None:
        self._dispatch("on_epoch_end", tracker, epoch, logs)

    def __len__(self) -> int:
        return len(self._callbacks)