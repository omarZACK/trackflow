"""Abstract base class for third-party trackflow plugins.

A plugin is a distributable Python package that registers one or more
adapters (framework adapters, model loggers, param extractors, artifact
loggers, or callbacks) into trackflow's global registries. Plugins never
need to modify trackflow's source -- they hook in purely via entry points.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class AbstractPlugin(ABC):
    """Interface every trackflow plugin package must implement.

    A plugin package exposes one entry point under the ``trackflow.plugins``
    group pointing at a callable or class implementing this interface. See
    :mod:`trackflow.plugins.loader` for how these are discovered and invoked.

    Example ``pyproject.toml`` for a third-party plugin package::

        [project.entry-points."trackflow.plugins"]
        lightning = "trackflow_lightning.plugin:LightningPlugin"
    """

    #: Unique, human-readable name for logging/diagnostics.
    name: str = "unnamed_plugin"

    @abstractmethod
    def register(self) -> None:
        """Register this plugin's adapters into the global registries.

        Called once during plugin discovery. Implementations should import
        their adapter classes and call the relevant
        ``GlobalRegistry.<category>.register(...)`` methods here -- for
        example::

            def register(self) -> None:
                from trackflow.core.registry import GlobalRegistry
                from trackflow_lightning.adapter import LightningAdapter
                GlobalRegistry.frameworks.register(LightningAdapter())
        """
        raise NotImplementedError