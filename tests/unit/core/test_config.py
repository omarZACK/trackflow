"""Unit tests for trackflow.core.config.TrackerConfig."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from trackflow.core.config import TrackerConfig


def test_minimal_valid_config() -> None:
    config = TrackerConfig(experiment_name="My Experiment")
    assert config.experiment_name == "My Experiment"
    assert config.tracking_uri == "sqlite:///mlflow.db"
    assert config.auto_log_env is True


def test_blank_experiment_name_rejected() -> None:
    with pytest.raises(ValidationError):
        TrackerConfig(experiment_name="   ")


def test_blank_tracking_uri_rejected() -> None:
    with pytest.raises(ValidationError):
        TrackerConfig(experiment_name="exp", tracking_uri="  ")


def test_custom_tags_and_flags() -> None:
    config = TrackerConfig(
        experiment_name="exp",
        tags={"team": "research"},
        auto_log_hardware=False,
        raise_on_backend_error=True,
    )
    assert config.tags == {"team": "research"}
    assert config.auto_log_hardware is False
    assert config.raise_on_backend_error is True