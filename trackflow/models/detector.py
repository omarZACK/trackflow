"""Framework auto-detection for :meth:`ExperimentTracker.log_model`.

Tries every registered :class:`AbstractModelLogger` in priority order and
uses the first one whose ``supports()`` returns True. This means adding
support for a new ML framework never requires touching this file --
just register a new logger with the appropriate priority.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from trackflow.core.exceptions import UnsupportedModelError
from trackflow.models.base import AbstractModelLogger
from trackflow.models.sklearn_logger import SklearnModelLogger
from trackflow.models.tf_logger import TensorflowModelLogger
from trackflow.models.torch_logger import TorchModelLogger
from trackflow.models.transformers_logger import TransformersModelLogger
from trackflow.models.xgboost_logger import XgboostModelLogger

logger = logging.getLogger("trackflow.models.detector")

# Ordered by priority, descending. Transformers is checked before Torch
# since PreTrainedModel instances also subclass torch.nn.Module.
_DEFAULT_LOGGERS: list[AbstractModelLogger] = sorted(
    [
        TransformersModelLogger(),
        SklearnModelLogger(),
        TorchModelLogger(),
        XgboostModelLogger(),
        TensorflowModelLogger(),
    ],
    key=lambda logger_instance: logger_instance.priority,
    reverse=True,
)


def detect_model_logger(model: Any) -> Optional[AbstractModelLogger]:
    """Find the first registered logger that supports ``model``.

    Each ``supports()`` check is wrapped so an optional-dependency import
    failure inside one logger (e.g. torch not installed) never blocks
    checking the remaining loggers.
    """
    for candidate in _DEFAULT_LOGGERS:
        try:
            if candidate.supports(model):
                return candidate
        except Exception:
            logger.debug("Logger %s.supports() raised; skipping.", candidate.framework_name, exc_info=True)
            continue
    return None


def detect_and_log_model(backend: Any, model: Any, artifact_path: str = "model", **kwargs: Any) -> None:
    """Detect ``model``'s framework and log it via the matching MLflow flavor.

    Raises:
        UnsupportedModelError: If no registered logger supports this model
            type. This is intentionally strict (unlike auto-instrumentation
            hooks) since a silent no-op here would be confusing -- users
            calling ``log_model`` expect either success or a clear error.
    """
    model_logger = detect_model_logger(model)
    if model_logger is None:
        raise UnsupportedModelError(
            f"No registered model logger supports {type(model)!r}. "
            "Supported frameworks: sklearn, PyTorch, XGBoost, TensorFlow/Keras, "
            "Transformers. Register a custom AbstractModelLogger for other frameworks."
        )

    logger.info("Logging model via %s flavor.", model_logger.framework_name)
    model_logger.log(backend, model, artifact_path, **kwargs)