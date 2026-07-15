"""Unit tests for trackflow.hardware.gpu_detector.NvidiaGpuDetector."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from trackflow.hardware.gpu_detector import NvidiaGpuDetector, _to_float


def test_to_float_parses_valid_numbers() -> None:
    assert _to_float("42.5") == 42.5
    assert _to_float("0") == 0.0


def test_to_float_returns_none_for_invalid_input() -> None:
    assert _to_float("N/A") is None
    assert _to_float("") is None
    assert _to_float(None) is None


@patch("trackflow.hardware.gpu_detector.shutil.which", return_value=None)
def test_is_available_false_when_nvidia_smi_missing(mock_which: MagicMock) -> None:
    detector = NvidiaGpuDetector()
    assert detector.is_available() is False


@patch("trackflow.hardware.gpu_detector.shutil.which", return_value=None)
def test_detect_returns_empty_list_when_unavailable(mock_which: MagicMock) -> None:
    detector = NvidiaGpuDetector()
    assert detector.detect() == []


@patch("trackflow.hardware.gpu_detector.shutil.which", return_value="/usr/bin/nvidia-smi")
@patch("trackflow.hardware.gpu_detector._get_compute_capabilities", return_value={0: "8.6"})
@patch("trackflow.hardware.gpu_detector._get_cuda_version", return_value="12.2")
@patch("trackflow.hardware.gpu_detector._run_nvidia_smi")
def test_detect_parses_single_gpu_row(
    mock_run: MagicMock,
    mock_cuda: MagicMock,
    mock_caps: MagicMock,
    mock_which: MagicMock,
) -> None:
    mock_run.return_value = [
        ["0", "NVIDIA A100-SXM4-40GB", "535.104.05", "40960", "1024", "39936", "12", "45", "70.5"]
    ]

    detector = NvidiaGpuDetector()
    gpus = detector.detect()

    assert len(gpus) == 1
    gpu = gpus[0]
    assert gpu.index == 0
    assert gpu.name == "NVIDIA A100-SXM4-40GB"
    assert gpu.driver_version == "535.104.05"
    assert gpu.total_memory_mb == 40960.0
    assert gpu.used_memory_mb == 1024.0
    assert gpu.free_memory_mb == 39936.0
    assert gpu.utilization_percent == 12.0
    assert gpu.temperature_celsius == 45.0
    assert gpu.power_draw_watts == 70.5
    assert gpu.cuda_version == "12.2"
    assert gpu.compute_capability == "8.6"


@patch("trackflow.hardware.gpu_detector.shutil.which", return_value="/usr/bin/nvidia-smi")
@patch("trackflow.hardware.gpu_detector._get_compute_capabilities", return_value={})
@patch("trackflow.hardware.gpu_detector._get_cuda_version", return_value=None)
@patch("trackflow.hardware.gpu_detector._run_nvidia_smi")
def test_detect_parses_multiple_gpus_chip_agnostically(
    mock_run: MagicMock,
    mock_cuda: MagicMock,
    mock_caps: MagicMock,
    mock_which: MagicMock,
) -> None:
    """The detector must handle any GPU name string without hardcoded matching."""
    mock_run.return_value = [
        ["0", "Tesla T4", "470.129.06", "15360", "500", "14860", "5", "40", "30.0"],
        ["1", "Tesla T4", "470.129.06", "15360", "600", "14760", "8", "42", "31.0"],
    ]

    detector = NvidiaGpuDetector()
    gpus = detector.detect()

    assert len(gpus) == 2
    assert {g.name for g in gpus} == {"Tesla T4"}
    assert {g.index for g in gpus} == {0, 1}


@patch("trackflow.hardware.gpu_detector.shutil.which", return_value="/usr/bin/nvidia-smi")
@patch("trackflow.hardware.gpu_detector._run_nvidia_smi", side_effect=Exception("boom"))
def test_detect_returns_empty_list_on_unexpected_error(
    mock_run: MagicMock, mock_which: MagicMock
) -> None:
    detector = NvidiaGpuDetector()
    assert detector.detect() == []