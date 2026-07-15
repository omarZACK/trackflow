"""Run lifecycle context manager for trackflow.

:class:`RunContext` wraps an MLflow run and guarantees exception-safe
start/end semantics, nested run support, and timing/status metadata,
independent of how the caller uses it.
"""

from __future__ import annotations

import logging
import time
import traceback
from types import TracebackType
from typing import Any, Optional

logger = logging.getLogger("trackflow.run")


class RunContext:
    """Context manager representing a single MLflow run.

    Instances are created by :meth:`trackflow.core.tracker.ExperimentTracker.start_run`
    and should not be constructed directly by users.

    Attributes:
        run_id: The MLflow run ID once the run has started.
        experiment_id: The MLflow experiment ID this run belongs to.
        parent_run_id: The parent run ID, if this is a nested run.
        start_time: Unix timestamp when the run started.
        end_time: Unix timestamp when the run ended (None while active).
    """

    def __init__(
        self,
        backend: Any,
        run_name: Optional[str] = None,
        nested: bool = False,
        tags: Optional[dict[str, Any]] = None,
        raise_on_backend_error: bool = False,
    ) -> None:
        self._backend = backend
        self._run_name = run_name
        self._nested = nested
        self._tags = tags or {}
        self._raise_on_backend_error = raise_on_backend_error

        self.run_id: Optional[str] = None
        self.experiment_id: Optional[str] = None
        self.parent_run_id: Optional[str] = None
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.status: str = "SCHEDULED"

    def __enter__(self) -> "RunContext":
        self.start_time = time.time()
        try:
            active_run = self._backend.start_run(
                run_name=self._run_name,
                nested=self._nested,
                tags=self._tags,
            )
            self.run_id = active_run.info.run_id
            self.experiment_id = active_run.info.experiment_id
            self.parent_run_id = active_run.data.tags.get("mlflow.parentRunId")
            self.status = "RUNNING"
            logger.info("Run started: %s (nested=%s)", self.run_id, self._nested)
        except Exception:
            self.status = "FAILED_TO_START"
            if self._raise_on_backend_error:
                raise
            logger.warning("Failed to start MLflow run", exc_info=True)
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> bool:
        self.end_time = time.time()
        duration = (self.end_time - self.start_time) if self.start_time else None

        final_status = "FINISHED" if exc_type is None else "FAILED"
        self.status = final_status

        try:
            if exc_type is not None:
                error_summary = "".join(
                    traceback.format_exception(exc_type, exc_value, exc_tb)
                )
                self._backend.set_tags(
                    {
                        "trackflow.exception_type": exc_type.__name__,
                        "trackflow.exception_message": str(exc_value),
                    }
                )
                self._backend.log_text(error_summary, "trackflow_traceback.txt")
                logger.error(
                    "Run %s failed after %.2fs: %s",
                    self.run_id,
                    duration or 0.0,
                    exc_value,
                )

            if duration is not None:
                self._backend.log_metric("trackflow.run_duration_seconds", duration)

            self._backend.end_run(status="FINISHED" if exc_type is None else "FAILED")
            logger.info("Run ended: %s (status=%s)", self.run_id, final_status)
        except Exception:
            if self._raise_on_backend_error:
                raise
            logger.warning("Error while finalizing MLflow run", exc_info=True)

        return False

    def __repr__(self) -> str:
        return (
            f"RunContext(run_id={self.run_id!r}, status={self.status!r}, "
            f"nested={self._nested})"
        )