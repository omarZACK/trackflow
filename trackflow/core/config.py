"""Configuration models for trackflow.

Uses Pydantic for validation, environment-variable overrides, and clear
error messages when users misconfigure the tracker.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TrackerConfig(BaseModel):
    """Validated configuration for :class:`~trackflow.core.tracker.ExperimentTracker`.

    Attributes:
        experiment_name: Name of the MLflow experiment. Created if it does
            not already exist.
        tracking_uri: MLflow tracking URI. Can be a local path (e.g.
            ``"./mlruns"``), a remote HTTP(S) server, or a database URI.
        registry_uri: Optional separate URI for the MLflow model registry.
            Defaults to ``tracking_uri`` when not provided.
        artifact_location: Optional custom artifact storage location for the
            experiment (e.g. an S3 bucket). Only used when the experiment is
            created for the first time.
        tags: Default tags applied to every run created by this tracker.
        auto_log_env: Whether to automatically capture and log the Python /
            OS / package environment on run start.
        auto_log_hardware: Whether to automatically capture and log
            CPU/GPU hardware information on run start.
        auto_log_git: Whether to automatically capture Git commit, branch,
            and diff information on run start.
        log_system_metrics: Whether to periodically log system metrics
            (CPU/GPU utilization, memory) during the run.
        raise_on_backend_error: If True, backend (MLflow) errors propagate
            as exceptions. If False, they are logged as warnings and
            swallowed, keeping the user's training loop uninterrupted.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=False)

    experiment_name: str = Field(..., min_length=1)
    tracking_uri: str = Field(default="sqlite:///mlflow.db")
    registry_uri: Optional[str] = Field(default=None)
    artifact_location: Optional[str] = Field(default=None)
    tags: dict[str, Any] = Field(default_factory=dict)
    auto_log_env: bool = Field(default=True)
    auto_log_hardware: bool = Field(default=True)
    auto_log_git: bool = Field(default=True)
    log_system_metrics: bool = Field(default=False)
    raise_on_backend_error: bool = Field(default=False)

    @field_validator("experiment_name")
    @classmethod
    def _strip_experiment_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("experiment_name must not be blank")
        return stripped

    @field_validator("tracking_uri")
    @classmethod
    def _strip_tracking_uri(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tracking_uri must not be blank")
        return stripped