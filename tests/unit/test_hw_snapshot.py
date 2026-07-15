"""Unit tests for trackflow.hardware.hw_snapshot.capture_hardware_snapshot."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from trackflow.hardware.hw_snapshot import capture_hardware_snapshot


def test_snapshot_falls_back_to_cpu_only_when_no_gpu() -> None:
    with patch("trackflow.hardware.hw_snapshot._ACCELERATOR_DETECTORS", []):
        snapshot = capture_hardware_snapshot()

    assert snapshot.has_gpu is False
    assert snapshot.gpu_count == 0
    assert snapshot.accelerator_backend == "none"
    assert snapshot.cpu is not None


def test_snapshot_uses_gpu_when_detector_reports_devices() -> None:
    fake_detector = MagicMock()
    fake_detector.is_available.return_value = True
    fake_detector.detect.return_value = [MagicMock()]

    with patch(
        "trackflow.hardware.hw_snapshot._ACCELERATOR_DETECTORS",
        [("cuda", fake_detector)],
    ):
        snapshot = capture_hardware_snapshot()

    assert snapshot.accelerator_backend == "cuda"
    assert snapshot.gpu_count == 1


def test_snapshot_swallows_detector_exceptions() -> None:
    broken_detector = MagicMock()
    broken_detector.is_available.side_effect = Exception("boom")

    with patch(
        "trackflow.hardware.hw_snapshot._ACCELERATOR_DETECTORS",
        [("cuda", broken_detector)],
    ):
        snapshot = capture_hardware_snapshot()

    assert snapshot.accelerator_backend == "none"
    assert snapshot.gpu_count == 0


def test_to_flat_dict_contains_expected_keys() -> None:
    snapshot = capture_hardware_snapshot()
    flat = snapshot.to_flat_dict()

    assert "hardware.accelerator_backend" in flat
    assert "hardware.gpu_count" in flat
    assert "hardware.cpu.processor" in flat