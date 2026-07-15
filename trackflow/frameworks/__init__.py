"""Framework adapters package.

Importing this package registers all built-in framework adapters into
``GlobalRegistry.frameworks``. Third-party adapters can be added the same
way -- import their module and call ``GlobalRegistry.frameworks.register(...)``.
"""

from __future__ import annotations

from trackflow.core.registry import GlobalRegistry
from trackflow.frameworks.sklearn_adapter import SklearnAdapter
from trackflow.frameworks.torch_adapter import TorchAdapter
from trackflow.frameworks.transformers_adapter import TransformersAdapter

GlobalRegistry.frameworks.register(TransformersAdapter())
GlobalRegistry.frameworks.register(TorchAdapter())
GlobalRegistry.frameworks.register(SklearnAdapter())

__all__ = [
    "SklearnAdapter",
    "TorchAdapter",
    "TransformersAdapter",
]