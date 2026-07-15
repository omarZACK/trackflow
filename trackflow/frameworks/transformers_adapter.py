"""Framework adapter for Hugging Face Transformers models.

Extends the generic PyTorch instrumentation with Transformers-specific
config logging (model type, hidden size, number of layers, etc.), read
directly from ``model.config`` so it works for any current or future
architecture without hardcoding model names.
"""

from __future__ import annotations

import logging
from typing import Any

from trackflow.frameworks.base import AbstractFrameworkAdapter
from trackflow.frameworks.torch_adapter import TorchAdapter

logger = logging.getLogger("trackflow.frameworks.transformers_adapter")


class TransformersAdapter(AbstractFrameworkAdapter):
    """Auto-logs config and architecture metadata for Transformers models."""

    priority = 20  # Higher than TorchAdapter, since these models also subclass nn.Module.
    framework_name = "transformers"

    def __init__(self) -> None:
        self._torch_adapter = TorchAdapter()

    def supports(self, model: Any) -> bool:
        try:
            from transformers import PreTrainedModel
        except ImportError:
            return False
        return isinstance(model, PreTrainedModel)

    def attach(self, model: Any, tracker: Any) -> None:
        self._torch_adapter.attach(model, tracker)

        try:
            config_dict = model.config.to_dict()
        except Exception:
            logger.warning("Failed to read Transformers model config.", exc_info=True)
            return

        flat_config = {
            f"model.config.{k}": v
            for k, v in config_dict.items()
            if isinstance(v, (str, int, float, bool)) or v is None
        }
        tracker.log_params(flat_config)