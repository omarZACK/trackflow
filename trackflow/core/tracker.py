"""Public entry point of trackflow: :class:`ExperimentTracker`.

This module ties together configuration, the MLflow backend, run lifecycle
management, and the plugin registry into the single object users interact
with. Its goal is to eliminate MLflow boilerplate while remaining a thin,
predictable facade over well-tested sub-modules.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import trackflow.frameworks  # noqa: F401     (registers built-in framework adapters)
from trackflow.core.config import TrackerConfig
from trackflow.core.exceptions import RunNotActiveError
from trackflow.core.registry import GlobalRegistry
from trackflow.core.run import RunContext
from trackflow.mlflow_backend.client import MlflowBackend

logger = logging.getLogger("trackflow.tracker")


class ExperimentTracker:
    """High-level, MLflow-backed experiment tracker.

    This is the main public API of trackflow. It is intentionally thin:
    all MLflow-specific logic lives in :mod:`trackflow.mlflow_backend`, all
    run lifecycle logic lives in :mod:`trackflow.core.run`, and all
    extensibility is delegated to the plugin registry.

    Example:
        >>> tracker = ExperimentTracker(
        ...     experiment_name="Car Price Prediction",
        ...     tracking_uri="sqlite:///mlflow.db",
        ... )
        >>> with tracker.start_run():
        ...     tracker.log_params({"lr": 0.001, "batch_size": 32})
        ...     tracker.log_metric("RMSE", 2.31)
    """

    def __init__(
        self,
        experiment_name: str,
        tracking_uri: str = "sqlite:///mlflow.db",
        registry_uri: Optional[str] = None,
        artifact_location: Optional[str] = None,
        tags: Optional[dict[str, Any]] = None,
        auto_log_env: bool = True,
        auto_log_hardware: bool = True,
        auto_log_git: bool = True,
        log_system_metrics: bool = False,
        raise_on_backend_error: bool = False,
    ) -> None:
        self.config = TrackerConfig(
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            registry_uri=registry_uri,
            artifact_location=artifact_location,
            tags=tags or {},
            auto_log_env=auto_log_env,
            auto_log_hardware=auto_log_hardware,
            auto_log_git=auto_log_git,
            log_system_metrics=log_system_metrics,
            raise_on_backend_error=raise_on_backend_error,
        )

        self._backend = MlflowBackend(
            tracking_uri=self.config.tracking_uri,
            registry_uri=self.config.registry_uri,
        )
        self._backend.set_experiment(
            name=self.config.experiment_name,
            artifact_location=self.config.artifact_location,
        )

        self._active_run: Optional[RunContext] = None
        self.registry = GlobalRegistry

        logger.info(
            "ExperimentTracker initialized: experiment=%r tracking_uri=%r",
            self.config.experiment_name,
            self.config.tracking_uri,
        )

    def start_run(
        self,
        run_name: Optional[str] = None,
        nested: bool = False,
        tags: Optional[dict[str, Any]] = None,
    ) -> RunContext:
        """Start a new run and return its context manager.

        Args:
            run_name: Optional human-readable name for the run.
            nested: If True, this run is created as a child of the currently
                active run (must be called from within an outer
                ``with tracker.start_run():`` block).
            tags: Additional tags merged with the tracker's default tags.

        Returns:
            A :class:`RunContext` to be used as ``with tracker.start_run():``.
        """
        merged_tags = {**self.config.tags, **(tags or {})}
        run = RunContext(
            backend=self._backend,
            run_name=run_name,
            nested=nested,
            tags=merged_tags,
            raise_on_backend_error=self.config.raise_on_backend_error,
            auto_log_hardware=self.config.auto_log_hardware,
            auto_log_env=self.config.auto_log_env,
            auto_log_git=self.config.auto_log_git,
        )
        self._active_run = run
        return run

    def _require_active_run(self) -> None:
        if self._active_run is None or self._active_run.status != "RUNNING":
            raise RunNotActiveError(
                "No active run. Wrap calls in 'with tracker.start_run():'."
            )

    def log_params(self, params: Any) -> None:
        """Log hyperparameters from any supported source.

        Accepts dicts, dataclasses, Pydantic models, OmegaConf/Hydra
        configs, argparse namespaces, or any object with a compatible
        param extractor registered.
        """
        self._require_active_run()
        from trackflow.params.dict_extractor import extract_params

        flat_params = extract_params(params)
        self._backend.log_params(flat_params)

    def log_metric(
        self,
        name: str,
        value: float,
        step: Optional[int] = None,
    ) -> None:
        """Log a single, arbitrarily named metric value.

        Args:
            name: Metric name. Any string is accepted -- the library never
                assumes or restricts metric names.
            value: Numeric metric value.
            step: Optional step/epoch index for time series metrics.
        """
        self._require_active_run()
        self._backend.log_metric(name, value, step=step)

    def log_metrics(self, metrics: dict[str, float], step: Optional[int] = None) -> None:
        """Log multiple metrics at once."""
        self._require_active_run()
        self._backend.log_metrics(metrics, step=step)

    def log_model(self, model: Any, artifact_path: str = "model", **kwargs: Any) -> None:
        """Auto-detect the model's framework and log it with the correct MLflow flavor."""
        self._require_active_run()
        from trackflow.models.detector import detect_and_log_model

        detect_and_log_model(self._backend, model, artifact_path=artifact_path, **kwargs)

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        """Log a local file as a run artifact."""
        self._require_active_run()
        self._backend.log_artifact(local_path, artifact_path=artifact_path)

    def set_tags(self, tags: dict[str, Any]) -> None:
        """Attach arbitrary tags to the active run."""
        self._require_active_run()
        self._backend.set_tags(tags)

    def watch(self, model: Any) -> None:
        """Attach framework-specific auto-logging hooks to ``model``.

        Detects the model's framework via the registry and activates the
        matching adapter (e.g. PyTorch, sklearn, Transformers), which wires
        up automatic parameter/metric/callback logging for that framework.
        """
        self._require_active_run()
        adapter = self.registry.frameworks.resolve(model)
        if adapter is None:
            logger.warning(
                "No framework adapter found for %s; skipping auto-instrumentation.",
                type(model),
            )
            return
        adapter.attach(model, self)

    @property
    def active_run(self) -> Optional[RunContext]:
        """The currently active :class:`RunContext`, or None."""
        return self._active_run

    def __repr__(self) -> str:
        return (
            f"ExperimentTracker(experiment_name={self.config.experiment_name!r}, "
            f"tracking_uri={self.config.tracking_uri!r})"
        )