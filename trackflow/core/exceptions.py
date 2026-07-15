"""Custom exception hierarchy for trackflow.

All exceptions raised by the library inherit from :class:`TrackflowError`,
allowing users to catch any library-specific error with a single except
clause while still being able to catch more specific subclasses.
"""

from __future__ import annotations


class TrackflowError(Exception):
    """Base exception for all trackflow errors."""


class ConfigurationError(TrackflowError):
    """Raised when the tracker is misconfigured (invalid URIs, bad tags, etc.)."""


class RunNotActiveError(TrackflowError):
    """Raised when a logging method is called without an active run.

    Users must wrap logging calls in ``with tracker.start_run():`` before
    calling ``log_params``, ``log_metric``, ``log_model``, etc.
    """


class BackendError(TrackflowError):
    """Raised when the underlying MLflow backend fails unexpectedly."""


class HardwareDetectionError(TrackflowError):
    """Raised internally when hardware detection tooling (e.g. nvidia-smi) fails.

    This is caught internally by the hardware detection modules and never
    propagates to library users -- hardware auto-instrumentation must never
    crash a training run.
    """


class UnsupportedModelError(TrackflowError):
    """Raised when no registered model logger supports a given model type.

    Raised by :func:`trackflow.models.detector.detect_and_log_model` when
    ``tracker.log_model()`` is called with an object that doesn't match any
    registered framework (sklearn, PyTorch, XGBoost, TensorFlow/Keras,
    Transformers). Register a custom
    :class:`~trackflow.models.base.AbstractModelLogger` to add support for
    additional frameworks.
    """


class ParamExtractionError(TrackflowError):
    """Raised when a parameter source cannot be flattened into a dict.

    Raised by :func:`trackflow.params.dict_extractor.extract_params` when
    the given object is not a dict, dataclass, Pydantic model, OmegaConf
    config, argparse namespace, or any other object with a registered
    param extractor.
    """