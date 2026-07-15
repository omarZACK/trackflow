"""Generic parameter extraction supporting multiple config source types."""

from __future__ import annotations

import dataclasses
from typing import Any

from trackflow.core.exceptions import ParamExtractionError
from trackflow.utils.flattening import flatten_dict


def extract_params(source: Any) -> dict[str, Any]:
    """Convert any supported config object into a flat string-keyed dict.

    Supports plain dicts, dataclasses, Pydantic models (v1/v2), argparse
    Namespaces, and OmegaConf DictConfigs. Falls back to ``vars(source)``
    for arbitrary objects.
    """
    if source is None:
        return {}

    if isinstance(source, dict):
        return flatten_dict(source)

    if dataclasses.is_dataclass(source):
        return flatten_dict(dataclasses.asdict(source))

    if hasattr(source, "model_dump"):
        return flatten_dict(source.model_dump())

    if hasattr(source, "dict") and callable(source.dict):
        return flatten_dict(source.dict())

    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(source):
            return flatten_dict(OmegaConf.to_container(source, resolve=True))
    except ImportError:
        pass

    if hasattr(source, "__dict__"):
        return flatten_dict(vars(source))

    raise ParamExtractionError(
        f"Cannot extract parameters from object of type {type(source)!r}."
    )