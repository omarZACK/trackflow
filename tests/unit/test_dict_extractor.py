"""Unit tests for trackflow.params.dict_extractor.extract_params."""

from __future__ import annotations

import argparse
import dataclasses

import pytest

from trackflow.core.exceptions import ParamExtractionError
from trackflow.params.dict_extractor import extract_params


def test_extract_params_from_plain_dict() -> None:
    result = extract_params({"lr": 0.01, "batch_size": 32})
    assert result == {"lr": 0.01, "batch_size": 32}


def test_extract_params_from_nested_dict_flattens() -> None:
    result = extract_params({"model": {"lr": 0.01}})
    assert result == {"model.lr": 0.01}


def test_extract_params_from_dataclass() -> None:
    @dataclasses.dataclass
    class Config:
        lr: float
        batch_size: int

    result = extract_params(Config(lr=0.01, batch_size=32))
    assert result == {"lr": 0.01, "batch_size": 32}


def test_extract_params_from_nested_dataclass() -> None:
    @dataclasses.dataclass
    class ModelConfig:
        lr: float

    @dataclasses.dataclass
    class Config:
        model: ModelConfig

    result = extract_params(Config(model=ModelConfig(lr=0.01)))
    assert result == {"model.lr": 0.01}


def test_extract_params_from_argparse_namespace() -> None:
    ns = argparse.Namespace(lr=0.01, batch_size=32)
    result = extract_params(ns)
    assert result == {"lr": 0.01, "batch_size": 32}


def test_extract_params_raises_for_unsupported_type() -> None:
    with pytest.raises(ParamExtractionError):
        extract_params(object())


def test_extract_params_raises_for_plain_string() -> None:
    with pytest.raises(ParamExtractionError):
        extract_params("not a config")