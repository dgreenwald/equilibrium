"""
Plotting utilities for Equilibrium.

The module exposes plotting functions for rendering time-series and IRF plots, as well
as data preparation utilities for custom analysis workflows.

Plotting Functions
------------------
- :func:`plot_paths`: Low-level rendering of time-series panels with pagination
- :func:`plot_deterministic_results`: Plot DeterministicResult or SequenceResult objects
- :func:`plot_model_irfs`: Plot IRFs from multiple Model objects
- :func:`plot_irf_results`: Plot IRFs from IrfResult dictionaries
- :class:`PlotStyleSpec`: Shared styling (``PlotSpec`` is a backward-compatible alias)
- :class:`FigureSpec`: One figure set of saved results (what to plot), rendered
  with a shared ``PlotStyleSpec``

Data Preparation
----------------
- :func:`prepare_deterministic_paths`: Prepare harmonized paths for plotting or analysis
- :func:`overlay_to_result`: Convert external data to DeterministicResult format
- :class:`PreparedPaths`: Container for prepared deterministic paths

LaTeX Export
------------
- :func:`path_stats` / :func:`save_path_stats_to_latex`: min/max/last/... and
  values at chosen periods of plotted paths, as a LaTeX property list
  (``FigureSpec.save_stats_tex`` for a figure set)
"""

from .figure_spec import FigureSpec
from .latex import path_stats, save_path_stats_to_latex
from .plot import (
    PlotSpec,
    PlotStyleSpec,
    plot_deterministic_results,
    plot_irf_results,
    plot_model_irfs,
    plot_paths,
)
from .preparation import (
    PreparedPaths,
    overlay_to_result,
    prepare_deterministic_paths,
    resolve_overlay_data,
)

__all__ = [
    # Plotting functions
    "plot_paths",
    "plot_deterministic_results",
    "plot_model_irfs",
    "plot_irf_results",
    "PlotStyleSpec",
    "PlotSpec",
    "FigureSpec",
    # Data preparation
    "prepare_deterministic_paths",
    "PreparedPaths",
    "overlay_to_result",
    "resolve_overlay_data",
    # LaTeX export
    "path_stats",
    "save_path_stats_to_latex",
]
