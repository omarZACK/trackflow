"""Unit tests for trackflow.params.omegaconf_extractor.OmegaConfExtractor."""

from __future__ import annotations

import pytest

omegaconf = pytest.importorskip("omegaconf")

from omegaconf import OmegaConf  # noqa: E402

from trackflow.params.omegaconf_extractor import OmegaConfExtractor  # noqa: E402


def test_supports_true_for_dictconfig() -> None:
    cfg = OmegaConf.create({"lr": 0.01})
    assert OmegaConfExtractor().supports(cfg) is True


def test_supports_false_for_plain_dict() -> None:
    assert OmegaConfExtractor().supports({"lr": 0.01}) is False


def test_extract_flattens_nested_omegaconf_config() -> None:
    cfg = OmegaConf.create({"model": {"lr": 0.01, "layers": 3}})
    result = OmegaConfExtractor().extract(cfg)
    assert result == {"model.lr": 0.01, "model.layers": 3}