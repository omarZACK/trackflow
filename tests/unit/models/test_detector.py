"""Unit tests for trackflow.models.detector."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from trackflow.core.exceptions import UnsupportedModelError
from trackflow.models.detector import detect_and_log_model, detect_model_logger


class _FakeSklearnEstimator:
    """Mimics a scikit-learn estimator without requiring the dependency."""

    __module__ = "sklearn.linear_model"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X


def test_detect_model_logger_returns_none_for_unsupported_object() -> None:
    assert detect_model_logger(object()) is None


def test_detect_model_logger_finds_sklearn_logger() -> None:
    model = _FakeSklearnEstimator()
    model.__class__.__module__ = "sklearn.linear_model"
    found = detect_model_logger(model)
    assert found is not None
    assert found.framework_name == "sklearn"


def test_detect_and_log_model_raises_for_unsupported_model() -> None:
    backend = MagicMock()
    with pytest.raises(UnsupportedModelError):
        detect_and_log_model(backend, object())


def test_detect_and_log_model_delegates_to_matching_logger() -> None:
    backend = MagicMock()
    model = _FakeSklearnEstimator()
    model.__class__.__module__ = "sklearn.linear_model"

    detect_and_log_model(backend, model, artifact_path="model")

    backend.log_model.assert_called_once()
    args, kwargs = backend.log_model.call_args
    assert args[0] is model


def test_detect_model_logger_swallows_supports_exceptions() -> None:
    class BrokenLogger:
        framework_name = "broken"

        def supports(self, model):
            raise RuntimeError("boom")

    from trackflow.models import detector as detector_module

    original = detector_module._DEFAULT_LOGGERS
    detector_module._DEFAULT_LOGGERS = [BrokenLogger()]
    try:
        assert detect_model_logger(object()) is None
    finally:
        detector_module._DEFAULT_LOGGERS = original