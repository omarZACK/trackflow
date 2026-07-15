"""Parameter extraction for Pydantic models (v1 and v2)."""

from __future__ import annotations

from typing import Any

from trackflow.params.base import AbstractParamExtractor
from trackflow.utils.flattening import flatten_dict


class PydanticExtractor(AbstractParamExtractor):
    """Extracts parameters from any Pydantic ``BaseModel`` instance.

    Supports both Pydantic v1 (``.dict()``) and v2 (``.model_dump()``) by
    checking for either method at runtime, so it works regardless of which
    major version the user has installed.
    """

    priority = 10
    source_name = "pydantic"

    def supports(self, obj: Any) -> bool:
        return hasattr(obj, "model_dump") or (
            hasattr(obj, "dict") and hasattr(obj, "__fields__")
        )

    def extract(self, obj: Any) -> dict[str, Any]:
        if hasattr(obj, "model_dump"):
            as_dict = obj.model_dump()
        else:
            as_dict = obj.dict()
        return flatten_dict(as_dict)