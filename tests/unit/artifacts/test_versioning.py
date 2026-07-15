"""Unit tests for trackflow.artifacts.versioning."""

from __future__ import annotations

import os

from trackflow.artifacts.versioning import compute_directory_hash, compute_file_hash


def test_compute_file_hash_is_deterministic(tmp_path) -> None:
    file_path = tmp_path / "data.txt"
    file_path.write_text("hello world")

    hash1 = compute_file_hash(str(file_path))
    hash2 = compute_file_hash(str(file_path))
    assert hash1 == hash2


def test_compute_file_hash_changes_with_content(tmp_path) -> None:
    file_path = tmp_path / "data.txt"
    file_path.write_text("hello world")
    hash1 = compute_file_hash(str(file_path))

    file_path.write_text("goodbye world")
    hash2 = compute_file_hash(str(file_path))
    assert hash1 != hash2


def test_compute_directory_hash_is_deterministic(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("aaa")
    (tmp_path / "b.txt").write_text("bbb")

    hash1 = compute_directory_hash(str(tmp_path))
    hash2 = compute_directory_hash(str(tmp_path))
    assert hash1 == hash2


def test_compute_directory_hash_changes_with_new_file(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("aaa")
    hash1 = compute_directory_hash(str(tmp_path))

    (tmp_path / "b.txt").write_text("bbb")
    hash2 = compute_directory_hash(str(tmp_path))
    assert hash1 != hash2