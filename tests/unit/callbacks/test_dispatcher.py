"""Unit tests for trackflow.callbacks.dispatcher.CallbackDispatcher."""

from __future__ import annotations

from unittest.mock import MagicMock

from trackflow.callbacks.base import AbstractCallback
from trackflow.callbacks.dispatcher import CallbackDispatcher


class _RecordingCallback(AbstractCallback):
    def __init__(self, priority: int = 0) -> None:
        self.priority = priority
        self.events: list[str] = []

    def on_run_start(self, tracker) -> None:
        self.events.append("run_start")

    def on_run_end(self, tracker, status) -> None:
        self.events.append(f"run_end:{status}")

    def on_epoch_end(self, tracker, epoch, logs) -> None:
        self.events.append(f"epoch_end:{epoch}")

    def on_step_end(self, tracker, step, logs) -> None:
        self.events.append(f"step_end:{step}")


class _BrokenCallback(AbstractCallback):
    priority = 100

    def on_run_start(self, tracker) -> None:
        raise RuntimeError("boom")


def test_fire_run_start_calls_all_callbacks() -> None:
    cb1, cb2 = _RecordingCallback(), _RecordingCallback()
    dispatcher = CallbackDispatcher([cb1, cb2])
    dispatcher.fire_run_start(MagicMock())
    assert cb1.events == ["run_start"]
    assert cb2.events == ["run_start"]


def test_fire_run_end_passes_status() -> None:
    cb = _RecordingCallback()
    dispatcher = CallbackDispatcher([cb])
    dispatcher.fire_run_end(MagicMock(), "FINISHED")
    assert cb.events == ["run_end:FINISHED"]


def test_fire_epoch_end_and_step_end() -> None:
    cb = _RecordingCallback()
    dispatcher = CallbackDispatcher([cb])
    dispatcher.fire_epoch_end(MagicMock(), 3, {"loss": 0.1})
    dispatcher.fire_step_end(MagicMock(), 10, {"loss": 0.2})
    assert cb.events == ["epoch_end:3", "step_end:10"]


def test_broken_callback_does_not_block_others() -> None:
    broken = _BrokenCallback()
    healthy = _RecordingCallback()
    dispatcher = CallbackDispatcher([broken, healthy])
    dispatcher.fire_run_start(MagicMock())
    assert healthy.events == ["run_start"]


def test_add_and_remove_callback() -> None:
    dispatcher = CallbackDispatcher()
    cb = _RecordingCallback()
    dispatcher.add(cb)
    assert len(dispatcher) == 1
    dispatcher.remove(cb)
    assert len(dispatcher) == 0


def test_callbacks_sorted_by_priority_descending() -> None:
    low = _RecordingCallback(priority=1)
    high = _RecordingCallback(priority=10)
    dispatcher = CallbackDispatcher([low, high])
    assert dispatcher._callbacks[0] is high