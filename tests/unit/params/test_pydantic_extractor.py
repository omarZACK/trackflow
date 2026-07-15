"""Unit tests for trackflow.params.pydantic_extractor.PydanticExtractor."""

from __future__ import annotations

import pytest

pydantic = pytest.importorskip("pydantic")

from trackflow.params.pydantic_extractor import PydanticExtractor  # noqa: E402


class _Config(pydantic.BaseModel):
    lr: float
    batch_size: int


def test_supports_true_for_pydantic_model() -> None:
    assert PydanticExtractor().supports(_Config(lr=0.01, batch_size=32)) is True


def test_supports_false_for_non_pydantic_object() -> None:
    assert PydanticExtractor().supports(object()) is False


def test_extract_flattens_pydantic_model() -> None:
    result = PydanticExtractor().extract(_Config(lr=0.01, batch_size=32))
    assert result == {"lr": 0.01, "batch_size": 32}


def test_extract_via_dict_extractor_end_to_end() -> None:
    from trackflow.params.dict_extractor import extract_params

    result = extract_params(_Config(lr=0.01, batch_size=32))
    assert result == {"lr": 0.01, "batch_size": 32}