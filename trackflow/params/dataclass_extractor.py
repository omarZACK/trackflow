"""Parameter extraction for Python dataclasses."""

from __future__ import annotations

import dataclasses
from typing import Any

from trackflow.params.base import AbstractParamExtractor
from trackflow.utils.flattening import flatten_dict


class DataclassExtractor(AbstractParamExtractor):
    """Extracts parameters from any ``@dataclass``-decorated instance.

    Detection uses ``dataclasses.is_dataclass()`` rather than a hardcoded
    list of known config classes, so any current or future dataclass-based
    config (including nested dataclasses) is supported automatically.
    """

    priority = 10
    source_name = "dataclass"

    def supports(self, obj: Any) -> bool:
        return dataclasses.is_dataclass(obj) and not isinstance(obj, type)

    def extract(self, obj: Any) -> dict[str, Any]:
        as_dict = dataclasses.asdict(obj)
        return flatten_dict(as_dict)