"""MLflow model logging for native (non-sklearn-API) XGBoost boosters."""

from __future__ import annotations

import logging
from typing import Any

from trackflow.models.base import AbstractModelLogger

logger = logging.getLogger("trackflow.models.xgboost_logger")


class XgboostModelLogger(AbstractModelLogger):
    """Detects and logs native XGBoost ``Booster`` objects.

    Sklearn-API XGBoost estimators (``XGBClassifier``/``XGBRegressor``) are
    handled by :class:`~trackflow.models.sklearn_logger.SklearnModelLogger`
    instead, since they expose ``fit``/``predict``.
    """

    priority = 10
    framework_name = "xgboost"

    def supports(self, model: Any) -> bool:
        try:
            import xgboost as xgb
        except ImportError:
            return False
        return isinstance(model, xgb.Booster)

    def log(self, backend: Any, model: Any, artifact_path: str, **kwargs: Any) -> None:
        import mlflow.xgboost

        backend.log_model(model, mlflow.xgboost, artifact_path, **kwargs)