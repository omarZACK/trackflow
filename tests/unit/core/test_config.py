"""Unit tests for trackflow.core.config.TrackerConfig."""

from __future__ import annotations

import pytest

from trackflow.core.config import TrackerConfig


def test_minimal_valid_config() -> None:
    config = TrackerConfig(experiment_name="My Experiment")
    assert config.experiment_name == "My Experiment"
    assert config.tracking_uri == "sqlite:///mlflow.db"
    assert config.registry_uri is None
    assert config.artifact_location is None
    assert config.tags == {}
    assert config.auto_log_env is True
    assert config.auto_log_hardware is True
    assert config.auto_log_git is True
    assert config.log_system_metrics is False
    assert config.raise_on_backend_error is False


def test_config_accepts_custom_tracking_uri() -> None:
    config = TrackerConfig(
        experiment_name="My Experiment",
        tracking_uri="http://localhost:5000",
    )
    assert config.tracking_uri == "http://localhost:5000"


def test_config_accepts_custom_tags() -> None:
    config = TrackerConfig(
        experiment_name="My Experiment",
        tags={"team": "ml-platform"},
    )
    assert config.tags == {"team": "ml-platform"}


def test_config_rejects_empty_experiment_name() -> None:
    with pytest.raises(ValueError):
        TrackerConfig(experiment_name="")


def test_config_disables_auto_logging_flags() -> None:
    config = TrackerConfig(
        experiment_name="My Experiment",
        auto_log_env=False,
        auto_log_hardware=False,
        auto_log_git=False,
    )
    assert config.auto_log_env is False
    assert config.auto_log_hardware is False
    assert config.auto_log_git is False