"""MLflow model logging for PyTorch modules."""

from __future__ import annotations

import logging
from typing import Any

from trackflow.models.base import AbstractModelLogger

logger = logging.getLogger("trackflow.models.torch_logger")


class TorchModelLogger(AbstractModelLogger):
    """Detects and logs any ``torch.nn.Module`` instance.

    Detection is based on inheritance from ``torch.nn.Module`` rather than
    specific architectures, so custom models, third-party architectures,
    and any future PyTorch model class are all supported automatically.
    """

    priority = 10
    framework_name = "torch"

    def supports(self, model: Any) -> bool:
        try:
            import torch.nn as nn
        except ImportError:
            return False
        return isinstance(model, nn.Module)

    def log(self, backend: Any, model: Any, artifact_path: str, **kwargs: Any) -> None:
        import mlflow.pytorch

        backend.log_model(model, mlflow.pytorch, artifact_path, **kwargs)