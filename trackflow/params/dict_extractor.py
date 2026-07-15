"""Generic parameter extraction orchestrator supporting multiple config source types.

This module is the entry point used by
:meth:`trackflow.core.tracker.ExperimentTracker.log_params`. It tries
every registered :class:`AbstractParamExtractor` in priority order, and
falls back to treating the object as a plain dict if nothing else matches.
"""

from __future__ import annotations

import logging
from typing import Any

from trackflow.core.exceptions import ParamExtractionError
from trackflow.params.argparse_extractor import ArgparseExtractor
from trackflow.params.base import AbstractParamExtractor
from trackflow.params.dataclass_extractor import DataclassExtractor
from trackflow.params.omegaconf_extractor import OmegaConfExtractor
from trackflow.params.pydantic_extractor import PydanticExtractor
from trackflow.utils.flattening import flatten_dict

logger = logging.getLogger("trackflow.params.dict_extractor")

_DEFAULT_EXTRACTORS: list[AbstractParamExtractor] = sorted(
    [
        OmegaConfExtractor(),
        PydanticExtractor(),
        DataclassExtractor(),
        ArgparseExtractor(),
    ],
    key=lambda extractor: extractor.priority,
    reverse=True,
)


def extract_params(source: Any) -> dict[str, Any]:
    """Flatten ``source`` into a plain dict of MLflow-loggable parameters.

    Tries plain dicts first (the most common case), then every registered
    extractor in priority order.

    Raises:
        ParamExtractionError: If ``source`` is not a dict and no registered
            extractor supports it.
    """
    if isinstance(source, dict):
        return flatten_dict(source)

    for candidate in _DEFAULT_EXTRACTORS:
        try:
            if candidate.supports(source):
                return candidate.extract(source)
        except Exception:
            logger.debug(
                "Extractor %s.supports()/extract() raised; skipping.",
                candidate.source_name,
                exc_info=True,
            )
            continue

    raise ParamExtractionError(
        f"No registered param extractor supports {type(source)!r}. "
        "Supported sources: dict, dataclass, Pydantic model, OmegaConf/Hydra "
        "config, argparse.Namespace. Register a custom AbstractParamExtractor "
        "for other source types."
    )