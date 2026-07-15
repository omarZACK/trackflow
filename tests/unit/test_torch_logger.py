"""Unit tests for trackflow.models.torch_logger.TorchModelLogger."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from trackflow.models.torch_logger import TorchModelLogger  # noqa: E402


def test_supports_true_for_nn_module() -> None:
    model = torch.nn.Linear(4, 2)
    assert TorchModelLogger().supports(model) is True


def test_supports_false_for_non_torch_object() -> None:
    assert TorchModelLogger().supports(object()) is False