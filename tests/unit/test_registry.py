"""Unit tests for trackflow.core.registry.Registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from trackflow.core.registry import Registry


@dataclass
class _FakeAdapter:
    name: str
    priority: int
    matches: Any

    def supports(self, obj: Any) -> bool:
        return obj == self.matches


def test_register_and_resolve_highest_priority() -> None:
    registry: Registry[_FakeAdapter] = Registry()
    low = _FakeAdapter(name="low", priority=1, matches="model")
    high = _FakeAdapter(name="high", priority=10, matches="model")

    registry.register(low)
    registry.register(high)

    resolved = registry.resolve("model")
    assert resolved is high


def test_resolve_returns_none_when_no_match() -> None:
    registry: Registry[_FakeAdapter] = Registry()
    registry.register(_FakeAdapter(name="a", priority=1, matches="x"))

    assert registry.resolve("y") is None


def test_resolve_all_returns_every_match_in_priority_order() -> None:
    registry: Registry[_FakeAdapter] = Registry()
    a = _FakeAdapter(name="a", priority=1, matches="model")
    b = _FakeAdapter(name="b", priority=5, matches="model")

    registry.register(a)
    registry.register(b)

    matches = registry.resolve_all("model")
    assert matches == [b, a]


def test_unregister_removes_entry() -> None:
    registry: Registry[_FakeAdapter] = Registry()
    a = _FakeAdapter(name="a", priority=1, matches="model")
    registry.register(a)
    registry.unregister(a)

    assert len(registry) == 0
    assert registry.resolve("model") is None