"""Top-level hardware snapshot builder.

Aggregates CPU info and all detected accelerator backends (currently
NVIDIA via nvidia-smi; ROCm/MPS are future extension points registered
the same way) into a single :class:`HardwareSnapshot`.
"""

from __future__ import annotations

import logging

from trackflow.hardware.cpu_detector import detect_cpu
from trackflow.hardware.gpu_detector import NvidiaGpuDetector
from trackflow.hardware.hardware_info import HardwareSnapshot

logger = logging.getLogger("trackflow.hardware.snapshot")

# Ordered list of accelerator detectors to try. Future backends (ROCm,
# Intel GPU, Apple MPS) are added here without touching any other code.
_ACCELERATOR_DETECTORS = [
    ("cuda", NvidiaGpuDetector()),
]


def capture_hardware_snapshot() -> HardwareSnapshot:
    """Build a complete hardware snapshot for the current host.

    Never raises: any detection failure is logged and results in an empty
    GPU list / partially-populated CPU info, keeping the caller's training
    loop uninterrupted.
    """
    cpu_info = detect_cpu()

    accelerator_backend = "none"
    gpus = []

    for backend_name, detector in _ACCELERATOR_DETECTORS:
        try:
            if detector.is_available():
                detected = detector.detect()
                if detected:
                    gpus = detected
                    accelerator_backend = backend_name
                    break
        except Exception:
            logger.warning(
                "Accelerator detector %r failed; falling back to CPU-only.",
                backend_name,
                exc_info=True,
            )

    return HardwareSnapshot(
        cpu=cpu_info,
        gpus=gpus,
        accelerator_backend=accelerator_backend,
    )