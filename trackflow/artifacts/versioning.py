"""Lightweight artifact/dataset content hashing for reproducibility.

Computes a stable hash of a file's contents so runs can be tagged with a
fingerprint of their input data or artifacts, enabling detection of
silent data drift between runs without storing full data copies.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

_CHUNK_SIZE = 65536


def compute_file_hash(path: str, algorithm: str = "sha256") -> str:
    """Compute a hex digest of a file's contents.

    Args:
        path: Path to the file to hash.
        algorithm: Any algorithm name supported by :mod:`hashlib`
            (e.g. "sha256", "md5").

    Returns:
        The hex digest string.
    """
    hasher = hashlib.new(algorithm)
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_directory_hash(directory: str, algorithm: str = "sha256") -> str:
    """Compute a combined hash over every file in ``directory``, recursively.

    Files are processed in sorted relative-path order so the resulting
    hash is stable regardless of filesystem iteration order.
    """
    hasher = hashlib.new(algorithm)
    base = Path(directory)
    for file_path in sorted(base.rglob("*")):
        if file_path.is_file():
            hasher.update(str(file_path.relative_to(base)).encode("utf-8"))
            hasher.update(compute_file_hash(str(file_path), algorithm).encode("utf-8"))
    return hasher.hexdigest()