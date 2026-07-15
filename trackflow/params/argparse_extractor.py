"""Parameter extraction for argparse.Namespace objects."""

from __future__ import annotations

import argparse
from typing import Any

from trackflow.params.base import AbstractParamExtractor
from trackflow.utils.flattening import flatten_dict


class ArgparseExtractor(AbstractParamExtractor):
    """Extracts parameters from an ``argparse.Namespace``."""

    priority = 10
    source_name = "argparse"

    def supports(self, obj: Any) -> bool:
        return isinstance(obj, argparse.Namespace)

    def extract(self, obj: Any) -> dict[str, Any]:
        return flatten_dict(vars(obj))