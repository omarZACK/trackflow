"""Shared pytest fixtures for the trackflow test suite."""

from __future__ import annotations

import pytest


@pytest.fixture
def tmp_tracking_uri(tmp_path) -> str:
    """A temporary sqlite-backed MLflow tracking URI, isolated per test.

    MLflow's raw filesystem backend (e.g. a bare directory path) is
    deprecated and rejected by default in newer MLflow versions, so tests
    use a per-test sqlite database instead.
    """
    return f"sqlite:///{tmp_path}/mlflow.db"