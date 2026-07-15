"""Framework auto-detection for model logging.

Attempts to identify the model's framework (by class module path, to stay
chip/version-agnostic) and dispatch to the matching MLflow flavor.
"""

from __future__ import annotations

import logging
from typing import Any

from trackflow.core.exceptions import ModelLoggingError

logger = logging.getLogger("trackflow.models.detector")

_FRAMEWORK_FLAVOR_MAP: dict[str, str] = {
    "sklearn": "mlflow.sklearn",
    "xgboost": "mlflow.xgboost",
    "lightgbm": "mlflow.lightgbm",
    "catboost": "mlflow.catboost",
    "torch": "mlflow.pytorch",
    "tensorflow": "mlflow.tensorflow",
    "keras": "mlflow.keras",
    "transformers": "mlflow.transformers",
}


def _guess_framework(model: Any) -> str | None:
    module_path = type(model).__module__
    for key in _FRAMEWORK_FLAVOR_MAP:
        if module_path.startswith(key) or key in module_path:
            return key
    return None


def detect_and_log_model(backend: Any, model: Any, artifact_path: str = "model", **kwargs: Any) -> None:
    """Detect ``model``'s framework and log it via the matching MLflow flavor."""
    import importlib

    framework = _guess_framework(model)
    if framework is None:
        raise ModelLoggingError(
            f"Could not detect framework for model of type {type(model)!r}. "
            "Register a custom model logger plugin to support it."
        )

    flavor_module_path = _FRAMEWORK_FLAVOR_MAP[framework]
    flavor_module = importlib.import_module(flavor_module_path)

    logger.info("Logging model using flavor: %s", flavor_module_path)
    backend.log_model(model, flavor_module=flavor_module, artifact_path=artifact_path, **kwargs)