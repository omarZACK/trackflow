"""Shared pytest fixtures for trackflow tests."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Iterator

import pytest


@pytest.fixture
def tmp_tracking_uri() -> Iterator[str]:
    """Provide an isolated, SQLite-based MLflow tracking URI for each test."""
    tmp_dir = tempfile.mkdtemp(prefix="trackflow_test_")
    db_path = Path(tmp_dir) / "mlflow.db"
    yield f"sqlite:///{db_path}"
    shutil.rmtree(tmp_dir, ignore_errors=True)