"""Framework adapter for scikit-learn estimators.

Sklearn has no training-loop callback mechanism, so ``attach()`` performs
a one-shot capture: logging the estimator's constructor hyperparameters
(``get_params()``) so they don't need to be logged manually.
"""

from __future__ import annotations

import logging
from typing import Any

from trackflow.frameworks.base import AbstractFrameworkAdapter

logger = logging.getLogger("trackflow.frameworks.sklearn_adapter")


class SklearnAdapter(AbstractFrameworkAdapter):
    """Auto-logs hyperparameters for any scikit-learn compatible estimator."""

    priority = 10
    framework_name = "sklearn"

    def supports(self, model: Any) -> bool:
        module = type(model).__module__
        return hasattr(model, "get_params") and module.startswith("sklearn.")

    def attach(self, model: Any, tracker: Any) -> None:
        try:
            params = model.get_params()
        except Exception:
            logger.warning("Failed to read get_params() from sklearn estimator.", exc_info=True)
            return
        tracker.log_params({f"model.{k}": v for k, v in params.items()})