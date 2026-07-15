"""Unit tests for trackflow.models.sklearn_logger.SklearnModelLogger."""

from __future__ import annotations

from unittest.mock import MagicMock

from trackflow.models.sklearn_logger import SklearnModelLogger


class _FakeEstimator:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X


def test_supports_true_for_sklearn_namespaced_estimator() -> None:
    model = _FakeEstimator()
    model.__class__.__module__ = "sklearn.ensemble._forest"
    assert SklearnModelLogger().supports(model) is True


def test_supports_false_for_non_sklearn_object() -> None:
    assert SklearnModelLogger().supports(object()) is False


def test_supports_false_when_missing_predict() -> None:
    class NoPredict:
        def fit(self, X, y):
            return self

    model = NoPredict()
    model.__class__.__module__ = "sklearn.linear_model"
    assert SklearnModelLogger().supports(model) is False


def test_log_calls_backend_log_model_with_sklearn_flavor() -> None:
    backend = MagicMock()
    model = _FakeEstimator()

    SklearnModelLogger().log(backend, model, "model")

    backend.log_model.assert_called_once()
    args, kwargs = backend.log_model.call_args
    assert args[0] is model
    assert args[2] == "model"