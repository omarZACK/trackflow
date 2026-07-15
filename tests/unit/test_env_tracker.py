"""Unit tests for trackflow.environment.env_tracker."""

from __future__ import annotations

from trackflow.environment.env_tracker import capture_environment_snapshot


def test_capture_environment_snapshot_populates_core_fields() -> None:
    snapshot = capture_environment_snapshot()

    assert snapshot.python_version
    assert snapshot.os_name
    assert snapshot.hostname
    assert snapshot.username


def test_capture_environment_snapshot_includes_packages() -> None:
    snapshot = capture_environment_snapshot()
    assert isinstance(snapshot.installed_packages, dict)
    assert len(snapshot.installed_packages) > 0
    # pytest itself must always be discoverable in the test environment.
    assert "pytest" in {name.lower() for name in snapshot.installed_packages}


def test_to_flat_dict_contains_expected_keys() -> None:
    snapshot = capture_environment_snapshot()
    flat = snapshot.to_flat_dict()

    assert flat["env.python_version"] == snapshot.python_version
    assert flat["env.os_name"] == snapshot.os_name
    assert flat["env.hostname"] == snapshot.hostname


def test_packages_as_text_is_pip_freeze_format() -> None:
    snapshot = capture_environment_snapshot()
    text = snapshot.packages_as_text()
    lines = text.splitlines()

    assert len(lines) > 0
    for line in lines[:5]:
        assert "==" in line