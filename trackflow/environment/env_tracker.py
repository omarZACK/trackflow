"""Environment metadata capture: Python, OS, packages.

Collects everything needed to reproduce a run's software environment,
without depending on any specific ML framework.
"""

from __future__ import annotations

import getpass
import logging
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass, field

logger = logging.getLogger("trackflow.environment.env_tracker")


@dataclass
class EnvironmentSnapshot:
    """Snapshot of the Python/OS/package environment for a run."""

    python_version: str
    os_name: str
    os_version: str
    hostname: str
    username: str
    installed_packages: dict[str, str] = field(default_factory=dict)

    def to_flat_dict(self) -> dict[str, object]:
        flat: dict[str, object] = {
            "env.python_version": self.python_version,
            "env.os_name": self.os_name,
            "env.os_version": self.os_version,
            "env.hostname": self.hostname,
            "env.username": self.username,
        }
        return flat

    def packages_as_text(self) -> str:
        """Render installed packages as a pip-freeze-style text blob for artifact logging."""
        return "\n".join(f"{name}=={version}" for name, version in sorted(self.installed_packages.items()))


def _get_installed_packages() -> dict[str, str]:
    """Return installed package versions using importlib.metadata (no subprocess needed)."""
    packages: dict[str, str] = {}
    try:
        from importlib import metadata

        for dist in metadata.distributions():
            try:
                name = dist.metadata["Name"]
                version = dist.version
                if name and version:
                    packages[name] = version
            except Exception:
                continue
    except Exception:
        logger.warning("Failed to enumerate installed packages.", exc_info=True)
    return packages


def capture_environment_snapshot() -> EnvironmentSnapshot:
    """Capture the current Python/OS/package environment.

    Never raises: missing fields default to "unknown" so this can always
    be safely logged even in restricted or unusual environments (e.g.
    locked-down Kaggle/Colab containers).
    """
    try:
        hostname = socket.gethostname()
    except Exception:
        hostname = "unknown"

    try:
        username = getpass.getuser()
    except Exception:
        username = "unknown"

    return EnvironmentSnapshot(
        python_version=sys.version.split()[0],
        os_name=platform.system() or "unknown",
        os_version=platform.version() or "unknown",
        hostname=hostname,
        username=username,
        installed_packages=_get_installed_packages(),
    )