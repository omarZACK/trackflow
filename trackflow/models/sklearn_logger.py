"""MLflow model logging for scikit-learn estimators."""

from __future__ import annotations

import logging
from typing import Any

from trackflow.models.base import AbstractModelLogger

logger = logging.getLogger("trackflow.models.sklearn_logger")


class SklearnModelLogger(AbstractModelLogger):
    """Detects and logs any scikit-learn compatible estimator.

    Detection relies on the presence of ``fit``/``predict`` methods and
    module namespace, not a hardcoded list of estimator classes, so any
    current or future sklearn-compatible estimator (including custom
    subclasses) is supported.
    """

    priority = 10
    framework_name = "sklearn"

    def supports(self, model: Any) -> bool:
        module = type(model).__module__
        has_sklearn_api = hasattr(model, "fit") and hasattr(model, "predict")
        return has_sklearn_api and (
            module.startswith("sklearn.") or module.startswith("xgboost.sklearn")
        )

    def log(self, backend: Any, model: Any, artifact_path: str, **kwargs: Any) -> None:
        import mlflow.sklearn

        backend.log_model(model, mlflow.sklearn, artifact_path, **kwargs)