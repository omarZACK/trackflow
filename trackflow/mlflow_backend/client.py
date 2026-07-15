"""Thin abstraction over the MLflow client.

This is the *only* module in trackflow allowed to import ``mlflow``
directly. Every other module interacts with tracking functionality through
:class:`MlflowBackend`, which keeps the rest of the library decoupled from
MLflow's API and makes it possible to swap backends in the future.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import mlflow
from mlflow.entities import Run

from trackflow.core.exceptions import BackendError

logger = logging.getLogger("trackflow.mlflow_backend")

# MLflow enforces a max param value length; longer values are truncated
# rather than raising, since auto-logged hardware/env data can occasionally
# exceed this (e.g. long package lists concatenated by mistake).
_MAX_PARAM_VALUE_LENGTH = 500


class MlflowBackend:
    """Wraps the MLflow tracking client used by :class:`~trackflow.core.tracker.ExperimentTracker`."""

    def __init__(self, tracking_uri: str, registry_uri: Optional[str] = None) -> None:
        self.tracking_uri = tracking_uri
        self.registry_uri = registry_uri or tracking_uri

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(self.registry_uri)

        self._experiment_id: Optional[str] = None

    def set_experiment(
        self,
        name: str,
        artifact_location: Optional[str] = None,
    ) -> str:
        """Create the experiment if needed and select it as active.

        Args:
            name: Experiment name.
            artifact_location: Optional custom artifact storage location,
                only applied when the experiment is created for the first
                time (MLflow ignores this if the experiment already exists).
        """
        try:
            existing = mlflow.get_experiment_by_name(name)
            if existing is None and artifact_location is not None:
                experiment_id = mlflow.create_experiment(
                    name=name, artifact_location=artifact_location
                )
                self._experiment_id = experiment_id
            else:
                experiment = mlflow.set_experiment(experiment_name=name)
                self._experiment_id = experiment.experiment_id
            return self._experiment_id
        except Exception as exc:
            raise BackendError(f"Failed to set experiment {name!r}: {exc}") from exc

    def start_run(
        self,
        run_name: Optional[str] = None,
        nested: bool = False,
        tags: Optional[dict[str, Any]] = None,
    ) -> Run:
        return mlflow.start_run(run_name=run_name, nested=nested, tags=tags)

    def end_run(self, status: str = "FINISHED") -> None:
        mlflow.end_run(status=status)

    def log_params(self, params: dict[str, Any]) -> None:
        mlflow.log_params(params)

    def log_params_safe(self, params: dict[str, Any]) -> None:
        """Log params defensively: stringify, drop None, truncate long values.

        Used for auto-instrumentation (hardware/environment capture) where
        we never want a single malformed value to abort the run.
        """
        sanitized: dict[str, str] = {}
        for key, value in params.items():
            if value is None:
                continue
            text = str(value)
            if len(text) > _MAX_PARAM_VALUE_LENGTH:
                text = text[:_MAX_PARAM_VALUE_LENGTH]
            sanitized[key] = text

        if not sanitized:
            return

        try:
            mlflow.log_params(sanitized)
        except Exception:
            logger.warning("log_params_safe failed; skipping this batch.", exc_info=True)

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        mlflow.log_metric(key, value, step=step)

    def log_metrics(self, metrics: dict[str, float], step: Optional[int] = None) -> None:
        mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        mlflow.log_artifact(local_path, artifact_path=artifact_path)

    def log_text(self, text: str, artifact_file: str) -> None:
        mlflow.log_text(text, artifact_file)

    def set_tags(self, tags: dict[str, Any]) -> None:
        mlflow.set_tags(tags)

    def set_tags_safe(self, tags: dict[str, Any]) -> None:
        """Set tags defensively: stringify, drop None values.

        Used for auto-instrumentation where malformed values must never
        abort the run.
        """
        sanitized: dict[str, str] = {
            key: str(value) for key, value in tags.items() if value is not None
        }
        if not sanitized:
            return
        try:
            mlflow.set_tags(sanitized)
        except Exception:
            logger.warning("set_tags_safe failed; skipping this batch.", exc_info=True)

    def log_model(self, model: Any, flavor_module: Any, artifact_path: str, **kwargs: Any) -> None:
        flavor_module.log_model(model, artifact_path=artifact_path, **kwargs)

    def log_artifacts(self, local_dir: str, artifact_path: Optional[str] = None) -> None:
        mlflow.log_artifacts(local_dir, artifact_path=artifact_path)