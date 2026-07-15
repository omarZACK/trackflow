"""Chip-agnostic NVIDIA GPU detection via ``nvidia-smi``.

This detector never hardcodes GPU model names. It queries ``nvidia-smi``
for structured fields (name, memory, utilization, driver/CUDA version,
compute capability) and parses whatever is returned, so it works
identically for T4, V100, A100, H100, RTX 20/30/40 series, and any future
NVIDIA GPU without code changes.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from typing import Optional

from trackflow.core.exceptions import HardwareDetectionError
from trackflow.hardware.base import AbstractHardwareDetector
from trackflow.hardware.hardware_info import GpuInfo

logger = logging.getLogger("trackflow.hardware.gpu_detector")

_QUERY_FIELDS = [
    "index",
    "name",
    "driver_version",
    "memory.total",
    "memory.used",
    "memory.free",
    "utilization.gpu",
    "temperature.gpu",
    "power.draw",
]

_COMPUTE_CAP_FIELD = "compute_cap"


def _run_nvidia_smi(query_fields: list[str]) -> list[list[str]]:
    """Run nvidia-smi with the given query fields and return parsed rows."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        raise HardwareDetectionError("nvidia-smi not found on PATH.")

    fields = ",".join(query_fields)
    cmd = [
        executable,
        f"--query-gpu={fields}",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        raise HardwareDetectionError(f"nvidia-smi query failed: {exc}") from exc

    rows = []
    for line in result.stdout.strip().splitlines():
        if not line.strip():
            continue
        rows.append([cell.strip() for cell in line.split(",")])
    return rows


def _to_float(value: str) -> Optional[float]:
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _get_cuda_version() -> Optional[str]:
    """Read the CUDA runtime version reported by the driver via nvidia-smi -q."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        subprocess.run(
            [executable, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None

    try:
        header = subprocess.run(
            [executable],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        for line in header.stdout.splitlines():
            if "CUDA Version" in line:
                return line.split("CUDA Version:")[-1].strip().rstrip("|").strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        pass
    return None


def _get_compute_capabilities() -> dict[int, str]:
    """Best-effort per-GPU compute capability lookup (not all drivers expose this)."""
    try:
        rows = _run_nvidia_smi(["index", _COMPUTE_CAP_FIELD])
    except HardwareDetectionError:
        return {}

    capabilities: dict[int, str] = {}
    for row in rows:
        if len(row) < 2:
            continue
        try:
            idx = int(row[0])
        except ValueError:
            continue
        capabilities[idx] = row[1]
    return capabilities


class NvidiaGpuDetector(AbstractHardwareDetector):
    """Detects any NVIDIA GPU by reading live data from ``nvidia-smi``.

    No GPU model names are hardcoded anywhere in this class -- detection
    relies entirely on structured fields returned by the driver, so newly
    released NVIDIA chips are supported automatically.
    """

    priority = 100

    def is_available(self) -> bool:
        return shutil.which("nvidia-smi") is not None

    def detect(self) -> list[GpuInfo]:
        if not self.is_available():
            return []

        try:
            rows = _run_nvidia_smi(_QUERY_FIELDS)
        except Exception:
            logger.warning("GPU detection failed; returning no GPUs.", exc_info=True)
            return []

        cuda_version = _get_cuda_version()
        compute_caps = _get_compute_capabilities()

        gpus: list[GpuInfo] = []
        for row in rows:
            if len(row) < len(_QUERY_FIELDS):
                logger.warning("Unexpected nvidia-smi row format: %r", row)
                continue

            (
                index_str,
                name,
                driver_version,
                mem_total,
                mem_used,
                mem_free,
                util,
                temp,
                power,
            ) = row[: len(_QUERY_FIELDS)]

            try:
                index = int(index_str)
            except ValueError:
                continue

            gpus.append(
                GpuInfo(
                    index=index,
                    name=name,
                    driver_version=driver_version or None,
                    cuda_version=cuda_version,
                    total_memory_mb=_to_float(mem_total),
                    used_memory_mb=_to_float(mem_used),
                    free_memory_mb=_to_float(mem_free),
                    utilization_percent=_to_float(util),
                    temperature_celsius=_to_float(temp),
                    compute_capability=compute_caps.get(index),
                    power_draw_watts=_to_float(power),
                )
            )

        return gpus