"""Discovers and loads third-party trackflow plugins via entry points.

Plugins are ordinary pip-installable packages that declare an entry point
under the ``trackflow.plugins`` group. This module discovers all installed
plugins at runtime and calls their ``register()`` method, without
trackflow's core ever needing to import the plugin package directly.

Example third-party plugin package layout::

    trackflow_lightning/
        __init__.py
        plugin.py          # defines LightningPlugin(AbstractPlugin)
    pyproject.toml          # declares the entry point

pyproject.toml entry point declaration::

    [project.entry-points."trackflow.plugins"]
    lightning = "trackflow_lightning.plugin:LightningPlugin"

Usage::

    from trackflow.plugins.loader import discover_and_register_plugins
    discover_and_register_plugins()
"""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import Any

from trackflow.plugins.base import AbstractPlugin

logger = logging.getLogger("trackflow.plugins.loader")

ENTRY_POINT_GROUP = "trackflow.plugins"

_loaded_plugin_names: set[str] = set()


def discover_plugins() -> list[AbstractPlugin]:
    """Discover all installed plugins under the ``trackflow.plugins`` group.

    Each discovered entry point is loaded and instantiated. A plugin that
    fails to import or instantiate is logged and skipped -- one broken
    third-party package must never prevent trackflow or other plugins
    from working.

    Returns:
        A list of instantiated :class:`AbstractPlugin` objects.
    """
    discovered: list[AbstractPlugin] = []

    try:
        eps = entry_points(group=ENTRY_POINT_GROUP)
    except Exception:
        logger.warning("Failed to query entry points for plugin discovery.", exc_info=True)
        return discovered

    for ep in eps:
        try:
            plugin_class: Any = ep.load()
            plugin_instance = plugin_class()
            discovered.append(plugin_instance)
        except Exception:
            logger.warning("Failed to load plugin entry point %r; skipping.", ep.name, exc_info=True)
            continue

    return discovered


def discover_and_register_plugins() -> list[str]:
    """Discover installed plugins and call ``register()`` on each.

    Idempotent: plugins already registered in this process (tracked by
    name) are skipped on subsequent calls, so this can safely be called
    more than once (e.g. from both ``trackflow.__init__`` and user code).

    Returns:
        The list of plugin names that were successfully registered in
        this call (not including previously-registered ones).
    """
    newly_registered: list[str] = []

    for plugin in discover_plugins():
        if plugin.name in _loaded_plugin_names:
            continue
        try:
            plugin.register()
            _loaded_plugin_names.add(plugin.name)
            newly_registered.append(plugin.name)
            logger.info("Registered trackflow plugin: %s", plugin.name)
        except Exception:
            logger.warning("Plugin %r raised during register(); skipping.", plugin.name, exc_info=True)
            continue

    return newly_registered


def reset_plugin_registry_state() -> None:
    """Clear the record of loaded plugin names.

    Intended for test isolation only -- lets tests call
    ``discover_and_register_plugins()`` repeatedly without the idempotency
    guard skipping registration.
    """
    _loaded_plugin_names.clear()