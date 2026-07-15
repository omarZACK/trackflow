"""CPU and RAM detection, powered by ``psutil`` and ``platform``.

Deliberately framework-agnostic: works identically on Linux, Windows,
macOS, Docker, Kubernetes, and hosted notebook environments (Kaggle,
Colab) since it only relies on the standard library and ``psutil``.
"""

from __future__ import annotations

import logging
import platform

from trackflow.hardware.hardware_info import CpuInfo

logger = logging.getLogger("trackflow.hardware.cpu_detector")


def detect_cpu() -> CpuInfo:
    """Collect CPU and RAM information for the current host.

    Falls back gracefully (fields set to None) if ``psutil`` is
    unavailable or a particular metric cannot be read, since hardware
    detection must never crash a run.
    """
    processor = platform.processor() or platform.machine() or "unknown"
    architecture = platform.machine() or "unknown"

    physical_cores = None
    logical_cores = None
    max_frequency_mhz = None
    total_ram_gb = None
    available_ram_gb = None

    try:
        import psutil

        physical_cores = psutil.cpu_count(logical=False)
        logical_cores = psutil.cpu_count(logical=True)

        freq = psutil.cpu_freq()
        if freq is not None:
            max_frequency_mhz = freq.max or freq.current

        mem = psutil.virtual_memory()
        total_ram_gb = round(mem.total / (1024**3), 2)
        available_ram_gb = round(mem.available / (1024**3), 2)
    except Exception:
        logger.warning("Partial CPU/RAM detection failure; some fields may be None.", exc_info=True)

    return CpuInfo(
        processor=processor,
        architecture=architecture,
        physical_cores=physical_cores,
        logical_cores=logical_cores,
        max_frequency_mhz=max_frequency_mhz,
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
    )