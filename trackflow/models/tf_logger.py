"""MLflow model logging for TensorFlow/Keras models."""

from __future__ import annotations

import logging
from typing import Any

from trackflow.models.base import AbstractModelLogger

logger = logging.getLogger("trackflow.models.tf_logger")


class TensorflowModelLogger(AbstractModelLogger):
    """Detects and logs any ``tf.keras.Model`` instance.

    Detection uses ``isinstance`` against the Keras base class rather than
    matching specific model architectures, supporting custom Keras models,
    Functional/Sequential models, and future Keras releases alike.
    """

    priority = 10
    framework_name = "tensorflow"

    def supports(self, model: Any) -> bool:
        try:
            import tensorflow as tf
        except ImportError:
            return False
        return isinstance(model, tf.keras.Model)

    def log(self, backend: Any, model: Any, artifact_path: str, **kwargs: Any) -> None:
        import mlflow.tensorflow

        backend.log_model(model, mlflow.tensorflow, artifact_path, **kwargs)