"""Unit tests for trackflow.utils.flattening.flatten_dict."""

from __future__ import annotations

from trackflow.utils.flattening import flatten_dict


def test_flatten_dict_no_nesting_returns_same_keys() -> None:
    assert flatten_dict({"lr": 0.01, "batch_size": 32}) == {"lr": 0.01, "batch_size": 32}


def test_flatten_dict_single_level_nesting() -> None:
    nested = {"model": {"lr": 0.01, "layers": 3}}
    assert flatten_dict(nested) == {"model.lr": 0.01, "model.layers": 3}


def test_flatten_dict_multi_level_nesting() -> None:
    nested = {"a": {"b": {"c": 1}}}
    assert flatten_dict(nested) == {"a.b.c": 1}


def test_flatten_dict_preserves_lists_without_expanding() -> None:
    nested = {"model": {"layers": [64, 32, 16]}}
    flat = flatten_dict(nested)
    assert flat["model.layers"] == [64, 32, 16]


def test_flatten_dict_custom_separator() -> None:
    nested = {"a": {"b": 1}}
    assert flatten_dict(nested, separator="/") == {"a/b": 1}


def test_flatten_dict_empty_dict_returns_empty() -> None:
    assert flatten_dict({}) == {}