"""Generic file/directory artifact logging.

Handles the simplest case: logging an existing local file or directory
path as an MLflow artifact. This is the fallback used directly by
``tracker.log_artifact()`` and does not go through the plugin registry
since paths are unambiguous (no auto-detection needed).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from trackflow.core.exceptions import BackendError

logger = logging.getLogger("trackflow.artifacts.file_logger")


def log_file_artifact(backend: Any, local_path: str, artifact_path: Optional[str] = None) -> None:
    """Log a local file or directory as an artifact.

    Args:
        backend: The MLflow backend instance.
        local_path: Path to an existing local file or directory.
        artifact_path: Optional destination sub-path within the run's
            artifact store.

    Raises:
        BackendError: If ``local_path`` does not exist, or the backend
            call fails.
    """
    if not os.path.exists(local_path):
        raise BackendError(f"Cannot log artifact: path does not exist: {local_path!r}")

    try:
        if os.path.isdir(local_path):
            backend.log_artifacts(local_path, artifact_path=artifact_path)
        else:
            backend.log_artifact(local_path, artifact_path=artifact_path)
    except Exception as exc:
        raise BackendError(f"Failed to log artifact {local_path!r}: {exc}") from exc