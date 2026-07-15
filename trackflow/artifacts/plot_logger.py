"""Artifact logging for plotting library figures (Matplotlib, Plotly).

Detects the figure's originating library via module inspection rather
than a hardcoded whitelist of figure classes, so custom subclasses of
Figure objects are also supported.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any, Optional

from trackflow.artifacts.base import AbstractArtifactLogger

logger = logging.getLogger("trackflow.artifacts.plot_logger")


class MatplotlibPlotLogger(AbstractArtifactLogger):
    """Detects and logs any ``matplotlib.figure.Figure`` instance."""

    priority = 10
    artifact_type = "matplotlib_figure"

    def supports(self, obj: Any) -> bool:
        try:
            from matplotlib.figure import Figure
        except ImportError:
            return False
        return isinstance(obj, Figure)

    def log(self, backend: Any, obj: Any, artifact_path: Optional[str], **kwargs: Any) -> None:
        file_name = kwargs.pop("file_name", "figure.png")
        with tempfile.TemporaryDirectory() as tmp_dir:
            local_path = str(Path(tmp_dir) / file_name)
            obj.savefig(local_path, **kwargs)
            backend.log_artifact(local_path, artifact_path=artifact_path)


class PlotlyPlotLogger(AbstractArtifactLogger):
    """Detects and logs any ``plotly.graph_objects.Figure`` instance."""

    priority = 10
    artifact_type = "plotly_figure"

    def supports(self, obj: Any) -> bool:
        try:
            from plotly.graph_objects import Figure
        except ImportError:
            return False
        return isinstance(obj, Figure)

    def log(self, backend: Any, obj: Any, artifact_path: Optional[str], **kwargs: Any) -> None:
        file_name = kwargs.pop("file_name", "figure.html")
        with tempfile.TemporaryDirectory() as tmp_dir:
            local_path = str(Path(tmp_dir) / file_name)
            if file_name.endswith(".html"):
                obj.write_html(local_path, **kwargs)
            else:
                obj.write_image(local_path, **kwargs)
            backend.log_artifact(local_path, artifact_path=artifact_path)


_PLOT_LOGGERS: list[AbstractArtifactLogger] = [MatplotlibPlotLogger(), PlotlyPlotLogger()]


def log_plot(backend: Any, figure: Any, artifact_path: Optional[str] = None, **kwargs: Any) -> bool:
    """Detect the plotting library behind ``figure`` and log it.

    Returns:
        True if a matching logger was found and used, False otherwise.
    """
    for candidate in _PLOT_LOGGERS:
        try:
            if candidate.supports(figure):
                candidate.log(backend, figure, artifact_path, **kwargs)
                return True
        except Exception:
            logger.warning("Plot logger %s failed.", candidate.artifact_type, exc_info=True)
            continue
    return False