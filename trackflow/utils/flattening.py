"""Shared dict-flattening utility used by all parameter extractors.

Nested dicts/config objects are common (e.g. Hydra configs, nested
dataclasses). MLflow params must be flat key-value pairs, so every
extractor flattens through this single, well-tested function.
"""

from __future__ import annotations

from typing import Any


def flatten_dict(
    nested: dict[str, Any],
    parent_key: str = "",
    separator: str = ".",
) -> dict[str, Any]:
    """Recursively flatten a nested dict into dot-separated keys.

    Lists/tuples are kept as-is (stringified later by the backend) rather
    than being expanded, since exploding sequences into indexed keys is
    rarely what users want for hyperparameter logging.

    Example:
        >>> flatten_dict({"model": {"lr": 0.01, "layers": [64, 32]}})
        {'model.lr': 0.01, 'model.layers': [64, 32]}
    """
    flat: dict[str, Any] = {}
    for key, value in nested.items():
        full_key = f"{parent_key}{separator}{key}" if parent_key else str(key)
        if isinstance(value, dict):
            flat.update(flatten_dict(value, full_key, separator))
        else:
            flat[full_key] = value
    return flat