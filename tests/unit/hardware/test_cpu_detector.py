"""Unit tests for trackflow.hardware.cpu_detector.detect_cpu."""

from __future__ import annotations

from trackflow.hardware.cpu_detector import detect_cpu


def test_detect_cpu_returns_populated_info() -> None:
    info = detect_cpu()
    assert info.processor
    assert info.architecture
    assert info.logical_cores is None or info.logical_cores > 0
    assert info.total_ram_gb is None or info.total_ram_gb > 0


def test_detect_cpu_never_raises() -> None:
    # detect_cpu must be resilient even if psutil metrics are partially unavailable.
    info = detect_cpu()
    assert info is not None