"""Custom exception hierarchy for trackflow.

All exceptions raised by the library inherit from :class:`TrackflowError`,
allowing users to catch any library-specific error with a single except
clause while still being able to catch more specific subclasses.
"""

from __future__ import annotations


class TrackflowError(Exception):
    """Base exception for all trackflow errors."""


class ConfigurationError(TrackflowError):
    """Raised when the tracker is misconfigured (e.g. invalid tracking URI)."""


class RunNotActiveError(TrackflowError):
    """Raised when an operation requires an active run but none exists.

    Example:
        Calling ``tracker.log_metric(...)`` outside a
        ``with tracker.start_run():`` block.
    """


class RunAlreadyActiveError(TrackflowError):
    """Raised when starting a run while another non-nested run is active."""


class BackendError(TrackflowError):
    """Raised when the underlying MLflow backend operation fails."""


class ParamExtractionError(TrackflowError):
    """Raised when a parameter source cannot be converted to a flat dict."""


class ModelLoggingError(TrackflowError):
    """Raised when a model cannot be logged with any known framework flavor."""


class PluginError(TrackflowError):
    """Raised when a plugin fails to load, register, or execute."""


class HardwareDetectionError(TrackflowError):
    """Raised when hardware information cannot be collected.

    This is typically caught internally and logged as a warning rather than
    propagated, since hardware detection failures should never crash a run.
    """