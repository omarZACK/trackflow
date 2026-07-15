"""Unit tests for trackflow.frameworks.torch_adapter.TorchAdapter."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

from trackflow.frameworks.torch_adapter import TorchAdapter  # noqa: E402


def test_supports_true_for_nn_module() -> None:
    model = torch.nn.Linear(4, 2)
    assert TorchAdapter().supports(model) is True


def test_supports_false_for_non_torch_object() -> None:
    assert TorchAdapter().supports(object()) is False


def test_attach_logs_parameter_counts_and_class_name() -> None:
    tracker = MagicMock()
    model = torch.nn.Linear(4, 2)

    TorchAdapter().attach(model, tracker)

    tracker.log_params.assert_called_once()
    args, kwargs = tracker.log_params.call_args
    logged = args[0]
    assert logged["model.class_name"] == "Linear"
    assert logged["model.total_parameters"] == 10  # 4*2 weights + 2 bias
    assert logged["model.trainable_parameters"] == 10


def test_attach_logs_architecture_text_via_backend() -> None:
    tracker = MagicMock()
    model = torch.nn.Linear(4, 2)

    TorchAdapter().attach(model, tracker)

    tracker._backend.log_text.assert_called_once()
    args, kwargs = tracker._backend.log_text.call_args
    assert args[1] == "model_architecture.txt"


def test_attach_handles_frozen_parameters_correctly() -> None:
    tracker = MagicMock()
    model = torch.nn.Linear(4, 2)
    for p in model.parameters():
        p.requires_grad = False

    TorchAdapter().attach(model, tracker)

    args, kwargs = tracker.log_params.call_args
    assert args[0]["model.trainable_parameters"] == 0
    assert args[0]["model.total_parameters"] == 10


def test_attach_swallows_parameter_counting_exception() -> None:
    tracker = MagicMock()
    broken_model = MagicMock()
    broken_model.parameters.side_effect = RuntimeError("boom")

    TorchAdapter().attach(broken_model, tracker)

    tracker.log_params.assert_not_called()