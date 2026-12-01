"""``FigureSpec``: one figure set of saved results, rendered with shared styling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Union

# Solver (or saved-result type) -> result_kind of plot_deterministic_results.
RESULT_KINDS = {
    "deterministic": "sequence",  # deterministic.solve_sequence
    "linear_sequence": "linear_sequence",  # linear.solve_sequence_linear
    "path": "deterministic",  # a single saved DeterministicResult (result.save)
}

# PlotStyleSpec fields that hold per-group dicts and can be overridden per figure.
_STYLE_KEYS = ("group_titles", "group_colors", "group_styles", "marker_styles")


@dataclass(frozen=True)
class FigureSpec:
    """
    One figure set: which saved results to plot, and how this figure differs.

    Shared styling (titles, colors, transforms, ...) comes from the
    ``PlotStyleSpec`` passed to :meth:`render` as ``style``; a ``FigureSpec``
    only says what to plot.

    Parameters
    ----------
    result_labels : list of (model_label, experiment_label)
        Saved results drawn on the same panels.
    solver : {"deterministic", "linear_sequence", "path"}, default "deterministic"
        What produced the results: ``deterministic.solve_sequence``,
        ``linear.solve_sequence_linear``, or a single saved path
        (``DeterministicResult.save``, e.g. smoothed shocks' ``result``).
    name : str, optional
        Output subdirectory; defaults to one built from the labels.
    include_list : list of str, optional
        Variables to plot; defaults to the ``include_list`` given to ``render``.
    T_max : int, optional
        Periods to show; defaults to the ``T_max`` given to ``render``.
    overlay : bool, default False
        Overlay the ``overlay_data`` given to ``render``.
    overlay_date_zero : date-like, optional
        Data date aligned with path row 0 (the initial state; impact is row 1).
    deviation_from : (model_label, experiment_label), optional
        Plot every series as a difference from this result (one of
        ``result_labels``).
    style_overrides : dict, optional
        Per-figure changes merged over the ``PlotStyleSpec`` dicts, e.g.
        ``{"group_styles": {"baseline_tfp_shock": "--"}}``.
    plot_kwargs : dict, optional
        Extra keyword arguments for ``plot_deterministic_results``.

    Examples
    --------
    >>> FIGURE_SPECS = {
    ...     1: FigureSpec([("baseline", "tfp_shock")]),
    ...     2: FigureSpec([("baseline", "tfp_shock")], overlay=True,
    ...                 overlay_date_zero="2000-01-01"),
    ... }
    >>> for fig in FIGURE_SPECS.values():  # doctest: +SKIP
    ...     fig.render(style=plot_style, include_list=plot_vars, T_max=40,
    ...                overlay_data=df)
    """

    result_labels: Sequence[tuple[str, Optional[str]]]
    solver: str = "deterministic"
    name: Optional[str] = None
    include_list: Optional[Sequence[str]] = None
    T_max: Optional[int] = None
    overlay: bool = False
    overlay_date_zero: Any = None
    deviation_from: Optional[tuple[str, Optional[str]]] = None
    style_overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    plot_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.solver not in RESULT_KINDS:
            raise ValueError(
                f"solver must be one of {sorted(RESULT_KINDS)}, got {self.solver!r}"
            )
        if not self.result_labels:
            raise ValueError("result_labels must name at least one saved result")
        unknown = sorted(set(self.style_overrides) - set(_STYLE_KEYS))
        if unknown:
            raise ValueError(
                f"style_overrides keys must be among {_STYLE_KEYS}, got {unknown}"
            )
        if self.overlay_date_zero is not None and not self.overlay:
            raise ValueError("overlay_date_zero is set but overlay=False")
        if self.deviation_from is not None and tuple(self.deviation_from) not in {
            tuple(label) for label in self.result_labels
        }:
            raise ValueError("deviation_from must be one of result_labels")

    @property
    def result_kind(self) -> str:
        """``result_kind`` for ``plot_deterministic_results``."""
        return RESULT_KINDS[self.solver]

    def styled(self, style=None):
        """``style`` (a ``PlotStyleSpec``) with ``style_overrides`` merged in."""
        from .plot import PlotStyleSpec

        spec = style if style is not None else PlotStyleSpec()
        if not self.style_overrides:
            return spec
        return replace(
            spec,
            **{
                key: {**(getattr(spec, key) or {}), **overrides}
                for key, overrides in self.style_overrides.items()
            },
        )

    def render(
        self,
        *,
        style=None,
        include_list: Optional[Sequence[str]] = None,
        T_max: Optional[int] = None,
        overlay_data=None,
        overlay_aliases: Optional[Mapping[str, str]] = None,
        overlay_series_transforms: Union[None, str, Mapping] = None,
        plot_dir: Optional[Union[str, Path]] = None,
        **kwargs,
    ):
        """
        Load the saved results and plot them.

        Parameters
        ----------
        style : PlotStyleSpec, optional
            Shared styling and ``series_transforms``.
        include_list, T_max : optional
            Defaults when the item does not set them.
        overlay_data : DataFrame or dict, optional
            Data to overlay when ``overlay=True`` (ignored otherwise).
        overlay_aliases : dict, optional
            ``{model_variable: data_column}`` for differently named series.
        overlay_series_transforms : dict or "no_diff", optional
            Transforms for the overlay; default: the model's.
        plot_dir : path, optional
            Base directory; default ``<settings plot_dir>/<solver>``.
        **kwargs
            Passed to ``plot_deterministic_results``; overrides ``plot_kwargs``.

        Returns
        -------
        list of Path
            Paths of the saved figures.
        """
        from ..settings import get_settings
        from .plot import plot_deterministic_results

        if self.overlay and overlay_data is None:
            raise ValueError(
                f"FigureSpec {self.name or self.result_labels} overlays data; pass "
                "overlay_data to render()"
            )
        if plot_dir is None:
            plot_dir = Path(get_settings().paths.plot_dir) / self.solver

        overlay_args = {}
        if self.overlay:
            overlay_args = {
                "overlay_data": overlay_data,
                "overlay_date_zero": self.overlay_date_zero,
                "overlay_aliases": overlay_aliases,
                "overlay_series_transforms": overlay_series_transforms,
            }

        return plot_deterministic_results(
            result_labels=list(self.result_labels),
            result_kind=self.result_kind,
            include_list=self.include_list or include_list,
            T_max=self.T_max or T_max,
            plot_dir=plot_dir,
            subdir_name=self.name,
            prefix=self.solver,
            plot_spec=self.styled(style),
            deviation_from=self.deviation_from,
            **overlay_args,
            **{**self.plot_kwargs, **kwargs},
        )
