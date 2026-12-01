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

    def _overlay_args(self, overlay_data, overlay_aliases, overlay_series_transforms):
        if not self.overlay:
            return {}
        if overlay_data is None:
            raise ValueError(
                f"FigureSpec {self.name or list(self.result_labels)} overlays data; "
                "pass overlay_data"
            )
        return {
            "overlay_data": overlay_data,
            "overlay_date_zero": self.overlay_date_zero,
            "overlay_aliases": overlay_aliases,
            "overlay_series_transforms": overlay_series_transforms,
        }

    def prepare(
        self,
        *,
        style=None,
        include_list: Optional[Sequence[str]] = None,
        T_max: Optional[int] = None,
        overlay_data=None,
        overlay_aliases: Optional[Mapping[str, str]] = None,
        overlay_series_transforms: Union[None, str, Mapping] = None,
        save_dir: Optional[Union[str, Path]] = None,
    ):
        """
        The paths as :meth:`render` plots them (transforms, horizon, overlay,
        deviations), as a ``PreparedPaths``. Arguments as in :meth:`render`.
        """
        from .plot import _apply_deviation
        from .preparation import prepare_deterministic_paths

        overlay_args = self._overlay_args(
            overlay_data, overlay_aliases, overlay_series_transforms
        )
        overlay_name = self.plot_kwargs.get("overlay_name", "Data")
        transforms = self.plot_kwargs.get(
            "series_transforms", self.styled(style).series_transforms
        )
        prep = prepare_deterministic_paths(
            result_labels=list(self.result_labels),
            result_kind=self.result_kind,
            include_list=self.include_list or include_list,
            T_max=self.T_max or T_max,
            series_transforms=transforms,
            save_dir=save_dir,
            overlay_name=overlay_name,
            **overlay_args,
        )
        if self.deviation_from is not None:
            deviation_options = {
                name: self.plot_kwargs[name]
                for name in (
                    "deviation_include_vars",
                    "deviation_exclude_vars",
                    "deviation_apply_to_overlay",
                    "plot_deviation_baseline",
                    "deviation_label_suffix",
                )
                if name in self.plot_kwargs
            }
            _apply_deviation(
                prep,
                deviation_from=self.deviation_from,
                result_labels=list(self.result_labels),
                n_explicit=0,
                name_to_parts={},
                overlay_data=overlay_args.get("overlay_data"),
                overlay_name=overlay_name,
                **deviation_options,
            )
        return prep

    def save_stats_tex(
        self,
        *,
        key: Optional[str] = None,
        stats: Sequence[str] = ("min", "max", "last"),
        periods: Sequence[int] = (),
        include_overlay: bool = True,
        tex_dir: Optional[Union[str, Path]] = None,
        floatfmt: str = ".3f",
        **prepare_kwargs,
    ) -> Path:
        """
        Write statistics of the plotted paths for quoting in LaTeX.

        Values match the figure exactly (same preparation as :meth:`render`).
        Keys are ``<key>_<result>_<variable>_<stat>``; read them in LaTeX with
        ``\\pathstat{...}`` after ``\\input``-ing the file.

        Parameters
        ----------
        key : str, optional
            Namespace for the keys and file name; defaults to ``name``.
        stats, periods :
            See :func:`equilibrium.plot.path_stats`; ``periods=(1, 9)`` exports
            the values at impact and eight periods later.
        include_overlay : bool, default True
            Also export statistics of the overlay data.
        tex_dir : path, optional
            Default: ``<settings plot_dir>/tex``.
        floatfmt : str, default ".3f"
        **prepare_kwargs
            Passed to :meth:`prepare` (``style``, ``include_list``, ``T_max``,
            ``overlay_data``, ...).

        Returns
        -------
        Path
        """
        from .latex import save_path_stats_to_latex

        key = key or self.name
        if not key:
            raise ValueError("Give key=... (or set FigureSpec.name)")
        prep = self.prepare(**prepare_kwargs)
        exclude = ()
        if self.overlay and not include_overlay:
            exclude = (prep.result_names[-1],)
        return save_path_stats_to_latex(
            prep,
            key,
            stats=stats,
            periods=periods,
            exclude_groups=exclude,
            tex_dir=tex_dir,
            floatfmt=floatfmt,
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

        overlay_args = self._overlay_args(
            overlay_data, overlay_aliases, overlay_series_transforms
        )
        if plot_dir is None:
            plot_dir = Path(get_settings().paths.plot_dir) / self.solver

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
