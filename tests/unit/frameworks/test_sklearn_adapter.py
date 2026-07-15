"""Unit tests for trackflow.frameworks.sklearn_adapter.SklearnAdapter."""

from __future__ import annotations

from unittest.mock import MagicMock

from trackflow.frameworks.sklearn_adapter import SklearnAdapter


class _FakeEstimator:
    def get_params(self):
        return {"n_estimators": 100, "max_depth": 5}


class _BrokenEstimator:
    def get_params(self):
        raise RuntimeError("boom")


def test_supports_true_for_sklearn_estimator_with_get_params() -> None:
    model = _FakeEstimator()
    model.__class__.__module__ = "sklearn.ensemble._forest"
    assert SklearnAdapter().supports(model) is True


def test_supports_false_for_non_sklearn_module() -> None:
    model = _FakeEstimator()
    model.__class__.__module__ = "xgboost.sklearn"
    assert SklearnAdapter().supports(model) is False


def test_supports_false_when_missing_get_params() -> None:
    class NoGetParams:
        pass

    model = NoGetParams()
    model.__class__.__module__ = "sklearn.linear_model"
    assert SklearnAdapter().supports(model) is False


def test_attach_logs_prefixed_params() -> None:
    tracker = MagicMock()
    model = _FakeEstimator()

    SklearnAdapter().attach(model, tracker)

    tracker.log_params.assert_called_once_with(
        {"model.n_estimators": 100, "model.max_depth": 5}
    )


def test_attach_swallows_get_params_exception() -> None:
    tracker = MagicMock()
    model = _BrokenEstimator()

    SklearnAdapter().attach(model, tracker)

    tracker.log_params.assert_not_called()


def test_framework_name_and_priority() -> None:
    adapter = SklearnAdapter()
    assert adapter.framework_name == "sklearn"
    assert adapter.priority == 10