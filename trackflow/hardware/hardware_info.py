"""Data structures representing hardware snapshots.

These are plain, serializable dataclasses so they can be safely logged as
MLflow params/tags without any framework-specific dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GpuInfo:
    """Information about a single GPU device.

    All fields are populated by reading actual hardware information (e.g.
    via ``nvidia-smi``) rather than matching against a hardcoded list of
    known GPU model names, so any current or future NVIDIA GPU is
    supported without library changes.
    """

    index: int
    name: str
    driver_version: Optional[str] = None
    cuda_version: Optional[str] = None
    total_memory_mb: Optional[float] = None
    used_memory_mb: Optional[float] = None
    free_memory_mb: Optional[float] = None
    utilization_percent: Optional[float] = None
    temperature_celsius: Optional[float] = None
    compute_capability: Optional[str] = None
    power_draw_watts: Optional[float] = None

    def to_flat_dict(self, prefix: str = "") -> dict[str, object]:
        """Flatten into a dict suitable for MLflow tags/params logging."""
        p = f"{prefix}gpu.{self.index}."
        return {
            f"{p}name": self.name,
            f"{p}driver_version": self.driver_version,
            f"{p}cuda_version": self.cuda_version,
            f"{p}total_memory_mb": self.total_memory_mb,
            f"{p}used_memory_mb": self.used_memory_mb,
            f"{p}free_memory_mb": self.free_memory_mb,
            f"{p}utilization_percent": self.utilization_percent,
            f"{p}temperature_celsius": self.temperature_celsius,
            f"{p}compute_capability": self.compute_capability,
            f"{p}power_draw_watts": self.power_draw_watts,
        }


@dataclass
class CpuInfo:
    """Information about the host CPU."""

    processor: str
    architecture: str
    physical_cores: Optional[int] = None
    logical_cores: Optional[int] = None
    max_frequency_mhz: Optional[float] = None
    total_ram_gb: Optional[float] = None
    available_ram_gb: Optional[float] = None

    def to_flat_dict(self, prefix: str = "") -> dict[str, object]:
        p = f"{prefix}cpu."
        return {
            f"{p}processor": self.processor,
            f"{p}architecture": self.architecture,
            f"{p}physical_cores": self.physical_cores,
            f"{p}logical_cores": self.logical_cores,
            f"{p}max_frequency_mhz": self.max_frequency_mhz,
            f"{p}total_ram_gb": self.total_ram_gb,
            f"{p}available_ram_gb": self.available_ram_gb,
        }


@dataclass
class HardwareSnapshot:
    """Complete hardware snapshot for a run: CPU + all detected GPUs."""

    cpu: CpuInfo
    gpus: list[GpuInfo] = field(default_factory=list)
    accelerator_backend: str = "none"  # "cuda", "rocm", "mps", "none"

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)

    @property
    def has_gpu(self) -> bool:
        return self.gpu_count > 0

    def to_flat_dict(self) -> dict[str, object]:
        """Flatten the entire snapshot into MLflow-loggable key/value pairs."""
        flat: dict[str, object] = {
            "hardware.accelerator_backend": self.accelerator_backend,
            "hardware.gpu_count": self.gpu_count,
        }
        flat.update(self.cpu.to_flat_dict(prefix="hardware."))
        for gpu in self.gpus:
            flat.update(gpu.to_flat_dict(prefix="hardware."))
        return flat