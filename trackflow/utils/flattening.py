"""Utilities for flattening nested configuration structures."""

from __future__ import annotations

from typing import Any


def flatten_dict(d: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    """Recursively flatten a nested dict into dot-separated keys.

    Example:
        >>> flatten_dict({"model": {"lr": 0.01, "layers": 3}})
        {'model.lr': 0.01, 'model.layers': 3}
    """
    items: dict[str, Any] = {}
    for key, value in d.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else str(key)
        if isinstance(value, dict):
            items.update(flatten_dict(value, new_key, sep=sep))
        else:
            items[new_key] = value
    return items