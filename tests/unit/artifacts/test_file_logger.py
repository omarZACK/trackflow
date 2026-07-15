"""Unit tests for trackflow.artifacts.file_logger.log_file_artifact."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from trackflow.core.exceptions import BackendError
from trackflow.artifacts.file_logger import log_file_artifact


def test_log_file_artifact_raises_for_missing_path() -> None:
    backend = MagicMock()
    with pytest.raises(BackendError):
        log_file_artifact(backend, "/nonexistent/path/file.txt")


def test_log_file_artifact_calls_backend_for_file(tmp_path) -> None:
    file_path = tmp_path / "results.csv"
    file_path.write_text("a,b\n1,2")
    backend = MagicMock()

    log_file_artifact(backend, str(file_path))

    backend.log_artifact.assert_called_once()
    backend.log_artifacts.assert_not_called()


def test_log_file_artifact_calls_backend_for_directory(tmp_path) -> None:
    (tmp_path / "file1.txt").write_text("a")
    backend = MagicMock()

    log_file_artifact(backend, str(tmp_path))

    backend.log_artifacts.assert_called_once()
    backend.log_artifact.assert_not_called()


def test_log_file_artifact_wraps_backend_exceptions(tmp_path) -> None:
    file_path = tmp_path / "results.csv"
    file_path.write_text("a,b")
    backend = MagicMock()
    backend.log_artifact.side_effect = RuntimeError("s3 down")

    with pytest.raises(BackendError):
        log_file_artifact(backend, str(file_path))  