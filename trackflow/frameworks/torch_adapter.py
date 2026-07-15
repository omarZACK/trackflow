"""Framework adapter for PyTorch modules.

``attach()`` logs a one-shot architecture summary (total/trainable
parameter counts and a text repr of the module tree) since PyTorch has no
built-in training loop to hook into generically -- per-epoch metric
logging is left to the user calling ``tracker.log_metric`` in their loop,
or to a more specific adapter (e.g. Lightning) when available.
"""

from __future__ import annotations

import logging
from typing import Any

from trackflow.frameworks.base import AbstractFrameworkAdapter

logger = logging.getLogger("trackflow.frameworks.torch_adapter")


class TorchAdapter(AbstractFrameworkAdapter):
    """Auto-logs architecture metadata for any ``torch.nn.Module``."""

    priority = 10
    framework_name = "torch"

    def supports(self, model: Any) -> bool:
        try:
            import torch.nn as nn
        except ImportError:
            return False
        return isinstance(model, nn.Module)

    def attach(self, model: Any, tracker: Any) -> None:
        try:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        except Exception:
            logger.warning("Failed to count PyTorch model parameters.", exc_info=True)
            return

        tracker.log_params(
            {
                "model.total_parameters": total_params,
                "model.trainable_parameters": trainable_params,
                "model.class_name": type(model).__name__,
            }
        )
        try:
            tracker.log_artifact_text = getattr(tracker, "log_artifact_text", None)
            tracker._backend.log_text(str(model), "model_architecture.txt")
        except Exception:
            logger.warning("Failed to log PyTorch model architecture text.", exc_info=True)