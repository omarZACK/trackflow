"""Central registry for plugins and adapters.

The registry decouples the core tracker from concrete implementations of
framework adapters, metric loggers, artifact loggers, and callbacks. New
capabilities are added by registering an instance/class here -- the core
library never needs to change.

The registry uses a simple priority-ordered lookup: when :meth:`resolve` is
called with a candidate object (e.g. a model instance), each registered
entry is asked whether it ``supports`` that object, and the first match
(by descending priority) is returned.
"""

from __future__ import annotations

from typing import Any, Callable, Generic, Protocol, TypeVar, runtime_checkable

T = TypeVar("T")


@runtime_checkable
class SupportsMatch(Protocol):
    """Protocol that all registrable adapters/plugins must satisfy."""

    priority: int

    def supports(self, obj: Any) -> bool:
        """Return True if this entry can handle ``obj``."""
        ...


class Registry(Generic[T]):
    """A generic, priority-ordered registry of adapter-like objects.

    Example:
        >>> registry: Registry[SupportsMatch] = Registry()
        >>> registry.register(my_adapter)
        >>> match = registry.resolve(some_model)
    """

    def __init__(self) -> None:
        self._entries: list[T] = []

    def register(self, entry: T) -> None:
        """Register a new entry, keeping the list sorted by priority (desc)."""
        self._entries.append(entry)
        self._entries.sort(
            key=lambda e: getattr(e, "priority", 0), reverse=True
        )

    def unregister(self, entry: T) -> None:
        """Remove a previously registered entry, if present."""
        if entry in self._entries:
            self._entries.remove(entry)

    def resolve(self, obj: Any) -> T | None:
        """Return the highest-priority entry that supports ``obj``, or None."""
        for entry in self._entries:
            supports: Callable[[Any], bool] = getattr(entry, "supports")
            if supports(obj):
                return entry
        return None

    def resolve_all(self, obj: Any) -> list[T]:
        """Return every entry that supports ``obj``, in priority order."""
        return [e for e in self._entries if getattr(e, "supports")(obj)]

    def all(self) -> list[T]:
        """Return all registered entries, in priority order."""
        return list(self._entries)

    def clear(self) -> None:
        """Remove all registered entries."""
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"Registry({len(self._entries)} entries)"


class GlobalRegistry:
    """Namespace holding the process-wide default registries.

    Framework adapters, metric loggers, artifact loggers, and callback
    plugins each get their own :class:`Registry` instance. Plugins register
    themselves into these at import/discovery time (see
    :mod:`trackflow.plugins.loader`).
    """

    frameworks: Registry[Any] = Registry()
    artifact_loggers: Registry[Any] = Registry()
    callbacks: Registry[Any] = Registry()
    hardware_detectors: Registry[Any] = Registry()