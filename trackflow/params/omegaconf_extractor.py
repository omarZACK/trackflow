"""Parameter extraction for OmegaConf / Hydra configs.

OmegaConf is an optional dependency: this extractor's ``supports()``
always returns False if the package isn't installed, so importing
trackflow never requires OmegaConf.
"""

from __future__ import annotations

from typing import Any

from trackflow.params.base import AbstractParamExtractor
from trackflow.utils.flattening import flatten_dict


class OmegaConfExtractor(AbstractParamExtractor):
    """Extracts parameters from any OmegaConf ``DictConfig`` (e.g. Hydra configs)."""

    priority = 10
    source_name = "omegaconf"

    def supports(self, obj: Any) -> bool:
        try:
            from omegaconf import DictConfig
        except ImportError:
            return False
        return isinstance(obj, DictConfig)

    def extract(self, obj: Any) -> dict[str, Any]:
        from omegaconf import OmegaConf

        as_dict = OmegaConf.to_container(obj, resolve=True)
        return flatten_dict(as_dict)