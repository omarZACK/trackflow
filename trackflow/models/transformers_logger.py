"""MLflow model logging for Hugging Face Transformers models."""

from __future__ import annotations

import logging
from typing import Any

from trackflow.models.base import AbstractModelLogger

logger = logging.getLogger("trackflow.models.transformers_logger")


class TransformersModelLogger(AbstractModelLogger):
    """Detects and logs any Hugging Face ``PreTrainedModel`` instance.

    Detection uses inheritance from ``transformers.PreTrainedModel``,
    covering every current and future model architecture in the library
    (BERT, GPT-*, T5, LLaMA, custom fine-tunes, etc.) without hardcoding
    any model name.
    """

    priority = 20  # Checked before the generic torch logger, since most
    # Transformers models also subclass torch.nn.Module.
    framework_name = "transformers"

    def supports(self, model: Any) -> bool:
        try:
            from transformers import PreTrainedModel
        except ImportError:
            return False
        return isinstance(model, PreTrainedModel)

    def log(self, backend: Any, model: Any, artifact_path: str, **kwargs: Any) -> None:
        import mlflow.transformers

        backend.log_model(model, mlflow.transformers, artifact_path, **kwargs)