"""Unit tests for trackflow.plugins.loader."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from trackflow.plugins.base import AbstractPlugin
from trackflow.plugins.loader import (
    discover_and_register_plugins,
    discover_plugins,
    reset_plugin_registry_state,
)


class _FakePlugin(AbstractPlugin):
    name = "fake_plugin"
    register_called = False

    def register(self) -> None:
        _FakePlugin.register_called = True


class _BrokenRegisterPlugin(AbstractPlugin):
    name = "broken_register_plugin"

    def register(self) -> None:
        raise RuntimeError("registration boom")


def _make_entry_point(name: str, plugin_class: type) -> SimpleNamespace:
    return SimpleNamespace(name=name, load=lambda: plugin_class)


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    reset_plugin_registry_state()
    _FakePlugin.register_called = False
    yield
    reset_plugin_registry_state()


def test_discover_plugins_returns_empty_when_no_entry_points() -> None:
    with patch("trackflow.plugins.loader.entry_points", return_value=[]):
        assert discover_plugins() == []


def test_discover_plugins_instantiates_matching_entry_points() -> None:
    ep = _make_entry_point("fake", _FakePlugin)
    with patch("trackflow.plugins.loader.entry_points", return_value=[ep]):
        plugins = discover_plugins()
    assert len(plugins) == 1
    assert isinstance(plugins[0], _FakePlugin)


def test_discover_plugins_skips_broken_entry_point_load() -> None:
    def _broken_load():
        raise ImportError("no such module")

    ep = SimpleNamespace(name="broken", load=_broken_load)
    with patch("trackflow.plugins.loader.entry_points", return_value=[ep]):
        assert discover_plugins() == []


def test_discover_and_register_plugins_calls_register() -> None:
    ep = _make_entry_point("fake", _FakePlugin)
    with patch("trackflow.plugins.loader.entry_points", return_value=[ep]):
        registered = discover_and_register_plugins()
    assert registered == ["fake_plugin"]
    assert _FakePlugin.register_called is True


def test_discover_and_register_plugins_is_idempotent() -> None:
    ep = _make_entry_point("fake", _FakePlugin)
    with patch("trackflow.plugins.loader.entry_points", return_value=[ep]):
        first = discover_and_register_plugins()
        second = discover_and_register_plugins()
    assert first == ["fake_plugin"]
    assert second == []  # Already registered, skipped the second time.


def test_discover_and_register_plugins_swallows_register_exceptions() -> None:
    ep = _make_entry_point("broken_register", _BrokenRegisterPlugin)
    with patch("trackflow.plugins.loader.entry_points", return_value=[ep]):
        registered = discover_and_register_plugins()
    assert registered == []


def test_reset_plugin_registry_state_allows_re_registration() -> None:
    ep = _make_entry_point("fake", _FakePlugin)
    with patch("trackflow.plugins.loader.entry_points", return_value=[ep]):
        discover_and_register_plugins()
        reset_plugin_registry_state()
        second = discover_and_register_plugins()
    assert second == ["fake_plugin"]