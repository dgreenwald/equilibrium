from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from tabulate import tabulate

if TYPE_CHECKING:
    from ..model.model import Model
    from ..solvers.results import (
        DeterministicResult,
        IrfResult,
        SequenceResult,
        SeriesTransform,
    )


# Overlay styling presets
OVERLAY_STYLE_PRESETS = {
    "dashdot": {"linestyle": "-.", "linewidth": 2.0, "use_markers": False},
    "dashed": {"linestyle": "--", "linewidth": 2.0, "use_markers": False},
    "dotted": {"linestyle": ":", "linewidth": 2.0, "use_markers": False},
    "markers": {
        "linestyle": "none",
        "marker": "o",
        "use_markers": True,
        "markersize": 5.0,
    },
}
DEFAULT_OVERLAY_COLOR = "black"
DEFAULT_OVERLAY_STYLE = "dashdot"  # Dash-dot line ('-.')


class HarmonizedScalarFormatter(ScalarFormatter):
    """Scalar formatter with shared precision based on compact `%g` labels."""

    def __init__(self, *args, max_decimals: int = 3, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_decimals = max_decimals

    def _set_format(self):
        if len(self.locs) < 2:
            _locs = [*self.locs, *self.axis.get_view_interval()]
        else:
            _locs = self.locs

        scaled_locs = (np.asarray(_locs) - self.offset) / 10.0**self.orderOfMagnitude
        if len(self.locs) < 2:
            scaled_locs = scaled_locs[:-2]

        finite_locs = scaled_locs[np.isfinite(scaled_locs)]
        max_decimals = 0
        for loc in finite_locs:
            compact = f"{loc:g}"
            if "e" in compact or "E" in compact:
                mantissa = compact.split("e")[0].split("E")[0]
            else:
                mantissa = compact
            if "." in mantissa:
                max_decimals = max(max_decimals, len(mantissa.split(".")[1]))

        max_decimals = min(max_decimals, self.max_decimals)
        self.format = f"%1.{max_decimals}f"
        if self._usetex or self._useMathText:
            self.format = r"$\mathdefault{%s}$" % self.format


# Style-table field -> PlotStyleSpec dict it fills.
_STYLE_TABLE_FIELDS = {
    "title": "group_titles",
    "color": "group_colors",
    "linestyle": "group_styles",
    "marker": "marker_styles",
}


def _parse_style_entry(label: str, entry: Any) -> Dict[str, Any]:
    """One style-table entry -> ``{field: value}`` for the fields it sets."""
    order = tuple(_STYLE_TABLE_FIELDS)
    if isinstance(entry, str):
        return {"title": entry}
    if isinstance(entry, Mapping):
        unknown = sorted(set(entry) - set(order))
        if unknown:
            raise ValueError(
                f"Style for {label!r}: unknown fields {unknown}; use {order}"
            )
        return {k: v for k, v in entry.items() if v is not None}
    if isinstance(entry, (tuple, list)):
        if len(entry) > len(order):
            raise ValueError(
                f"Style for {label!r} has {len(entry)} values; at most "
                f"{len(order)} {order}"
            )
        return {k: v for k, v in zip(order, entry) if v is not None}
    raise TypeError(
        f"Style for {label!r} must be a str, tuple or dict, got {type(entry).__name__}"
    )


@dataclass(frozen=True)
class PlotStyleSpec:
    """
    Shared plot styling: titles, colors, line styles, transforms, ...

    One instance is typically shared by every figure of a project; a
    ``FigureSpec`` says what a given figure plots. ``PlotSpec`` is an alias
    kept for backward compatibility.
    """

    var_titles: Optional[Dict[str, str]] = None
    group_colors: Optional[Dict[str, str]] = None
    group_styles: Optional[Dict[str, str]] = None
    marker_styles: Optional[Dict[str, str]] = None
    group_titles: Optional[Dict[str, str]] = None
    legend_include: Optional[Sequence[str]] = None
    legend_exclude: Optional[Sequence[str]] = None
    band_groups: Optional[Dict[str, Sequence[str]]] = None
    band_colors: Optional[Dict[str, str]] = None
    band_alphas: Optional[Dict[str, float]] = None
    zero_line: Optional[bool] = None
    zero_line_kwargs: Optional[Dict[str, Any]] = None
    series_transforms: Optional[
        Mapping[str, Union["SeriesTransform", Mapping[str, Any]]]
    ] = None
    var_ylims: Optional[Dict[str, tuple[float, float]]] = None
    title_untitled_groups: Optional[bool] = None
    plot_kwargs: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_style_table(
        cls, table: Mapping[str, Any], **fields: Any
    ) -> "PlotStyleSpec":
        """
        Build a style spec from ``{label: style}`` entries that may be partial.

        Each entry gives any subset of title, color, line style and marker:

        - a tuple/list in that order, possibly shorter, ``None`` to skip a
          field: ``("Baseline", "firebrick")``, ``("Alt", None, "--")``;
        - a dict with keys among ``title``, ``color``, ``linestyle``,
          ``marker``: ``{"linestyle": "--"}``;
        - a string: the title only.

        Only the given fields are set, so the rest fall back field by field:
        ``plot_deterministic_results`` looks up ``"<model>_<experiment>"``,
        then ``"<model>"``, then ``"<experiment>"``, and finally uses the
        defaults (color cycle, solid line, no marker). Experiment results
        therefore inherit their model's style without being listed. Lines
        whose group has no title are labeled with their group name
        (``title_untitled_groups=True``) rather than dropped from the legend.

        Parameters
        ----------
        table : mapping
            ``{label: style}`` as above.
        **fields
            Other ``PlotStyleSpec`` fields (``var_titles``,
            ``series_transforms``, ``zero_line``, ...).

        Examples
        --------
        >>> spec = PlotStyleSpec.from_style_table(
        ...     {
        ...         "baseline": ("Baseline", "firebrick", "-", "o"),
        ...         "baseline_labor": ("Endogenous Labor", "cornflowerblue"),
        ...         "baseline_tfp_shock": {"linestyle": "--"},
        ...         "high_gam": "High Risk Aversion",
        ...     },
        ...     zero_line=True,
        ... )
        >>> spec.group_colors["baseline_labor"]
        'cornflowerblue'
        """
        owned = sorted(set(fields) & set(_STYLE_TABLE_FIELDS.values()))
        if owned:
            raise TypeError(f"{owned} come from the style table; edit the table")
        dicts: Dict[str, Dict[str, Any]] = {
            key: {} for key in _STYLE_TABLE_FIELDS.values()
        }
        for label, entry in table.items():
            for field_name, value in _parse_style_entry(label, entry).items():
                dicts[_STYLE_TABLE_FIELDS[field_name]][label] = value
        fields.setdefault("title_untitled_groups", True)
        return cls(**dicts, **fields)

    def to_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if self.var_titles is not None:
            kwargs["var_titles"] = self.var_titles
        if self.group_colors is not None:
            kwargs["group_colors"] = self.group_colors
        if self.group_styles is not None:
            kwargs["group_styles"] = self.group_styles
        if self.marker_styles is not None:
            kwargs["marker_styles"] = self.marker_styles
        if self.group_titles is not None:
            kwargs["group_titles"] = self.group_titles
        if self.legend_include is not None:
            kwargs["legend_include"] = self.legend_include
        if self.legend_exclude is not None:
            kwargs["legend_exclude"] = self.legend_exclude
        if self.band_groups is not None:
            kwargs["band_groups"] = self.band_groups
        if self.band_colors is not None:
            kwargs["band_colors"] = self.band_colors
        if self.band_alphas is not None:
            kwargs["band_alphas"] = self.band_alphas
        if self.zero_line is not None:
            kwargs["zero_line"] = self.zero_line
        if self.zero_line_kwargs is not None:
            kwargs["zero_line_kwargs"] = self.zero_line_kwargs
        if self.var_ylims is not None:
            kwargs["var_ylims"] = self.var_ylims
        if self.title_untitled_groups is not None:
            kwargs["title_untitled_groups"] = self.title_untitled_groups
        if self.plot_kwargs:
            kwargs.update(self.plot_kwargs)
        return kwargs


# Backward-compatible name.
PlotSpec = PlotStyleSpec


def _normalize_panel_line_specs(
    panel_lines: Optional[Mapping[str, Any]],
    *,
    coord_key: str,
    include_list: Sequence[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """Normalize per-panel line specs for ``axhline``/``axvline`` drawing."""
    if panel_lines is None:
        return {}
    if not isinstance(panel_lines, Mapping):
        raise TypeError(
            "panel line specs must be a mapping from panel name to spec(s)."
        )

    include_set = set(include_list)
    normalized: Dict[str, List[Dict[str, Any]]] = {}

    for panel_name, raw_specs in panel_lines.items():
        if panel_name not in include_set:
            raise ValueError(
                f"Panel line spec key '{panel_name}' is not in include_list."
            )

        # Strict API:
        #   {var: (value, specs)}
        #   {var: [(value1, specs1), (value2, specs2), ...]}
        is_single_pair = (
            isinstance(raw_specs, tuple)
            and len(raw_specs) == 2
            and isinstance(raw_specs[1], Mapping)
        )
        if is_single_pair:
            spec_items = [raw_specs]
        elif isinstance(raw_specs, Sequence) and not isinstance(
            raw_specs, (str, bytes, tuple)
        ):
            spec_items = list(raw_specs)
        else:
            raise TypeError(
                "Panel line specs for "
                f"'{panel_name}' must be a (value, specs) tuple or a sequence of such tuples."
            )

        panel_specs: List[Dict[str, Any]] = []
        for spec in spec_items:
            if not (
                isinstance(spec, tuple)
                and len(spec) == 2
                and isinstance(spec[1], Mapping)
            ):
                raise TypeError(
                    "Each panel line spec for "
                    f"'{panel_name}' must be a (value, specs) tuple."
                )
            value, specs = spec
            line_spec = {coord_key: value, **dict(specs)}
            panel_specs.append(line_spec)

        normalized[panel_name] = panel_specs

    return normalized


def _compute_irf_ylim(
    ydata: Sequence[np.ndarray],
    *,
    min_span: float = 1e-6,
    pad_frac: float = 0.1,
    include_zero: bool = False,
) -> Optional[tuple[float, float]]:
    """Compute finite y-axis limits for IRF-style plots."""
    finite_chunks: List[np.ndarray] = []
    for y in ydata:
        finite_y = np.asarray(y)[np.isfinite(y)]
        if finite_y.size:
            finite_chunks.append(finite_y)

    if not finite_chunks:
        return None

    combined = np.concatenate(finite_chunks)
    ymin = float(np.min(combined))
    ymax = float(np.max(combined))

    if include_zero:
        ymin = min(ymin, 0.0)
        ymax = max(ymax, 0.0)
    midpoint = 0.5 * (ymin + ymax)
    span = ymax - ymin

    if span < min_span:
        half_span = 0.5 * min_span
        ymin = midpoint - half_span
        ymax = midpoint + half_span
        span = min_span

    return (ymin - pad_frac * span, ymax + pad_frac * span)


def _save_plot_paths_csv(
    *,
    arr: np.ndarray,
    include_list: Sequence[str],
    var_indices: Sequence[int],
    group_names: Optional[Sequence[str]],
    group_indices: Sequence[int],
    grid: np.ndarray,
    drop_obs: int,
    csv_path: Path,
) -> None:
    """Save plotted path values in tidy long-form CSV format."""
    import pandas as pd

    rows = []
    if group_names is None:
        csv_group_names = ["Group 0"]
        csv_group_indices = [0]
    else:
        csv_group_names = [group_names[i] for i in group_indices]
        csv_group_indices = list(group_indices)

    for period, t in enumerate(grid):
        arr_period = drop_obs + period
        for var_name, var_idx in zip(include_list, var_indices):
            for group_name, group_idx in zip(csv_group_names, csv_group_indices):
                rows.append(
                    {
                        "period": t,
                        "variable": var_name,
                        "group": group_name,
                        "value": arr[group_idx, arr_period, var_idx],
                    }
                )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["period", "variable", "group", "value"]).to_csv(
        csv_path, index=False
    )


def plot_paths(
    path_vals: np.ndarray,
    full_list: Sequence[str],
    include_list: Sequence[str],
    title_str: Optional[str],
    x_str: str,
    prefix: str,
    group_names: Optional[Sequence[str]],
    plot_dir: Union[str, Path],
    *,
    plot_type: str = "pdf",
    alp: float = 1.0,
    style: str = "irf",
    max_per_page: int = 8,
    grid: Optional[np.ndarray] = None,
    n_per_row: int = 2,
    xbins: int = 5,
    ybins: Optional[int] = None,
    max_decimals: int = 3,
    drop_obs: int = 0,
    group_colors: Optional[Dict[str, str]] = None,
    group_styles: Optional[Dict[str, str]] = None,
    var_titles: Optional[Dict[str, str]] = None,
    group_titles: Optional[Dict[str, str]] = None,
    bigfont: int = 12,
    smallfont: int = 10,
    leg_outside: bool = False,
    show_grid: bool = False,
    adjust_y_axis: bool = True,
    plot_size: Optional[Tuple[float, float]] = None,
    use_markers: bool = True,
    marker_styles: Optional[Dict[str, str]] = None,
    fillstyle: str = "none",
    markersize: float = 3.0,
    mew: float = 1.5,
    lw: Optional[float] = None,
    marker_stride: Optional[int] = None,
    legend_include: Optional[Sequence[str]] = None,
    legend_exclude: Optional[Sequence[str]] = None,
    legend_loc: str = "best",
    title_untitled_groups: bool = False,
    zero_line: bool = False,
    zero_line_kwargs: Optional[Dict] = None,
    panel_hlines: Optional[Mapping[str, Any]] = None,
    panel_vlines: Optional[Mapping[str, Any]] = None,
    panel_hline_kwargs: Optional[Dict[str, Any]] = None,
    panel_vline_kwargs: Optional[Dict[str, Any]] = None,
    band_groups: Optional[Dict[str, Sequence[str]]] = None,
    band_colors: Optional[Dict[str, str]] = None,
    band_alphas: Optional[Dict[str, float]] = None,
    var_in_title: bool = False,
    var_ylims: Optional[Dict[str, tuple[float, float]]] = None,
    clear_previous: bool = True,
    announce_dir: bool = True,
    print_periods: Optional[Sequence[int]] = None,
    print_vars: Optional[Sequence[str]] = None,
    save_csv: bool = False,
    csv_filename: Optional[Union[str, Path]] = None,
) -> List[Path]:
    """
    Plot time-series paths by variable, optionally grouped with confidence bands.

    Parameters
    ----------
    path_vals : np.ndarray
        Array of shape ``(groups, periods, variables)``. Lower-dimensional input
        is automatically expanded so variables remain on the last axis.
    full_list : Sequence[str]
        Master list of variable names aligned with the third axis of
        ``path_vals``.
    include_list : Sequence[str]
        Ordered subset of variables from ``full_list`` to plot.
    title_str : str, optional
        Page title applied to the top row of subplots when ``var_in_title`` is
        ``False``.
    x_str : str
        Label for the horizontal axis.
    prefix : str
        Filename prefix for the paginated plots.
    group_names : Sequence[str], optional
        Names corresponding to the first axis of ``path_vals``. Used for
        legends, bands, and styling.
    plot_dir : Union[str, Path]
        Output directory for the rendered figures.
    plot_type : str, default "pdf"
        File extension for saved plots (e.g., "png", "pdf").
    alp : float, default 1.0
        Line transparency applied to plotted series.
    style : str, default ``\"irf\"``
        Named style switch used to toggle defaults for linewidth and layout.
    max_per_page : int, default 8
        Maximum number of subplots per page before starting a new figure.
    max_decimals : int, default 3
        Maximum number of decimals shown in y-axis tick labels after precision
        harmonization.
    adjust_y_axis : bool, default True
        Whether to compute panel-specific y-axis limits from the plotted data.
        When enabled, non-finite values are ignored and each panel receives a
        minimum total y-span of ``1e-6`` before padding is applied.
    grid : np.ndarray, optional
        Custom x-axis grid. Defaults to ``np.arange(drop_obs, Nt)``.
    drop_obs : int, default 0
        Number of initial observations to omit from plotted series.
    band_groups : dict, optional
        Mapping from band labels to pairs of group names whose values bound the
        filled region.
    group_colors, group_styles, marker_styles : dict, optional
        Styling dictionaries keyed by entries in ``group_names``.
    title_untitled_groups : bool, default False
        When ``group_titles`` is given, label groups missing from it with their
        own name instead of leaving them out of the legend.
    legend_include, legend_exclude : Sequence[str], optional
        Control which groups appear in the legend. Only one of the arguments may
        be supplied.
    zero_line : bool, default False
        Whether to overlay a horizontal reference line at zero.
    panel_hlines, panel_vlines : Mapping[str, ...], optional
        Per-panel horizontal/vertical reference lines keyed by variable name.
        Each value must be either a single ``(value, specs)`` tuple or a
        sequence of such tuples, where ``specs`` is a dict of matplotlib line
        kwargs. For horizontal lines, ``value`` is the y-coordinate; for
        vertical lines, ``value`` is the x-coordinate.
    panel_hline_kwargs, panel_vline_kwargs : dict, optional
        Default matplotlib kwargs merged into each panel line spec. Per-line
        dict spec values take precedence.
    clear_previous : bool, default True
        Remove previously generated ``prefix``-matching files before saving new
        pages.
    announce_dir : bool, default True
        Whether to print the output directory when rendering plots.
    print_periods : Sequence[int], optional
        Time indices to print a values table for. Periods are zero-based indices
        into the path array (before any custom ``grid`` transformation).
    print_vars : Sequence[str], optional
        Variables to include in the printed tables. Defaults to ``include_list``.
    save_csv : bool, default False
        Whether to save the plotted values as a tidy long-form CSV file.
    csv_filename : str or Path, optional
        CSV filename to write. Relative paths are resolved inside ``plot_dir``.
        Defaults to ``f"{prefix}.csv"`` when ``save_csv`` is true.

    Returns
    -------
    list[Path]
        Paths to the saved plot files.

    Raises
    ------
    ValueError
        If a requested variable or band specification cannot be resolved.
    """

    # --- defaults / normalization ---
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    if announce_dir:
        print(f"Saving plots to: {plot_dir.resolve()}")

    if not plot_type.startswith("."):
        plot_type = "." + plot_type

    group_colors = group_colors or {}
    group_styles = group_styles or {}
    var_titles = var_titles or {}
    marker_styles = marker_styles or {}
    zero_line_kwargs = {
        "color": "black",
        "linewidth": 1,
        "linestyle": ":",
    } | (zero_line_kwargs or {})
    panel_hline_kwargs = panel_hline_kwargs or {}
    panel_vline_kwargs = panel_vline_kwargs or {}
    band_groups = band_groups or {}
    band_colors = band_colors or {}
    band_alphas = band_alphas or {}

    panel_hlines_norm = _normalize_panel_line_specs(
        panel_hlines, coord_key="y", include_list=include_list
    )
    panel_vlines_norm = _normalize_panel_line_specs(
        panel_vlines, coord_key="x", include_list=include_list
    )

    # shape: ensure (G, T, V)
    arr = np.asarray(path_vals)
    while arr.ndim < 3:
        arr = arr[None, ...]
    n_group, nt, n_vars = arr.shape

    if grid is None:
        grid = np.arange(drop_obs, nt, dtype=int)
    grid = np.asarray(grid)
    if len(grid) != nt - drop_obs:
        raise ValueError(
            f"grid length ({len(grid)}) must match plotted periods ({nt - drop_obs})."
        )

    if lw is None:
        lw = 1.5 if style == "irf" else 1.0

    if marker_stride is None:
        marker_stride = max(1, round(len(grid) / 20))

    # --- legend include/exclude and bands filtering ---
    # Flatten band component groups to filter legend entries
    bands_list = [g for groups in band_groups.values() for g in groups]
    if group_names:
        base_group_names = [g for g in group_names if g not in bands_list]
    else:
        base_group_names = None

    if base_group_names is not None:
        if group_titles is None:
            group_titles = {g: g for g in base_group_names}
        elif title_untitled_groups:
            group_titles = {**{g: g for g in base_group_names}, **group_titles}
        if legend_exclude is not None and legend_include is not None:
            raise ValueError(
                "Provide either legend_include or legend_exclude, not both."
            )
        if legend_exclude is not None:
            legend_include = [
                g for g in base_group_names if g not in set(legend_exclude)
            ]
        elif legend_include is None:
            legend_include = list(base_group_names)
    add_legend = bool(
        base_group_names
        and any(
            g in (group_titles or {}) and g in (legend_include or [])
            for g in base_group_names
        )
    )

    # --- indices (precompute) ---
    var_indices: List[int] = []
    for v in include_list:
        if v not in full_list:
            raise ValueError(f"Variable '{v}' not found in full_list.")
        var_indices.append(full_list.index(v))

    group_index = {}
    if group_names is not None:
        group_index = {g: group_names.index(g) for g in group_names}

    csv_path: Optional[Path] = None
    if save_csv:
        csv_path = (
            Path(csv_filename) if csv_filename is not None else Path(f"{prefix}.csv")
        )
        if not csv_path.is_absolute():
            csv_path = plot_dir / csv_path

    if print_periods is not None:
        if print_vars is None:
            print_vars = list(include_list)
        else:
            print_vars = list(print_vars)

        print_var_indices = []
        for v in print_vars:
            if v not in full_list:
                raise ValueError(f"Variable '{v}' not found in full_list.")
            print_var_indices.append(full_list.index(v))

        if group_names is None:
            print_group_names = ["Group 0"]
            print_group_indices = [0]
        else:
            print_group_names = list(group_names)
            print_group_indices = list(range(len(print_group_names)))

        for period in print_periods:
            if period < 0 or period >= nt:
                raise ValueError(
                    f"print_periods entry {period} is out of bounds for Nt={nt}."
                )

            rows = []
            for vname, vidx in zip(print_vars, print_var_indices):
                row = [vname]
                row.extend(arr[g, period, vidx] for g in print_group_indices)
                rows.append(row)

            print(f"Values at period {period}")
            print(tabulate(rows, headers=["Variable", *print_group_names]))
            print()

    # --- layout helpers ---
    max_per_page = min(max_per_page, len(include_list))
    n_plots_total = len(include_list)

    if ybins is None:
        ybins = 5 if max_per_page < 5 else 4

    # --- clear previously saved pages, if requested ---
    saved_paths: List[Path] = []
    if clear_previous:
        for f in plot_dir.glob(f"{prefix}_page_*{plot_type}"):
            try:
                f.unlink()
            except OSError:
                pass
        if csv_path is not None:
            try:
                csv_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass

    if csv_path is not None:
        group_indices = (
            [group_index[g] for g in base_group_names]
            if base_group_names is not None
            else [0]
        )
        _save_plot_paths_csv(
            arr=arr,
            include_list=include_list,
            var_indices=var_indices,
            group_names=group_names,
            group_indices=group_indices,
            grid=grid,
            drop_obs=drop_obs,
            csv_path=csv_path,
        )

    # --- pagination loop ---
    total_done = 0
    page = 1
    while total_done < n_plots_total:
        remaining = n_plots_total - total_done
        n_this_page = min(max_per_page, remaining)
        rows_this_page = ((n_this_page - 1) // n_per_row) + 1

        # figure
        default_plot_size = (3.0 * n_per_row, 3.0 * rows_this_page)
        figsize = plot_size if plot_size else default_plot_size
        fig, axes = plt.subplots(
            nrows=math.ceil(n_this_page / n_per_row),
            ncols=n_per_row,
            figsize=figsize,
            constrained_layout=True,
        )
        axes = np.atleast_1d(axes).ravel()

        # draw panels for this page
        for i in range(n_this_page):
            ax = axes[i]
            vname = include_list[total_done + i]
            vidx = var_indices[total_done + i]
            title_text = var_titles.get(vname, vname)

            # compute y-lims if requested (collect across groups we will plot)
            if adjust_y_axis:
                ydata = []
                if base_group_names is None:
                    # no named groups; plot the first group's series
                    ydata.append(arr[0, drop_obs:, vidx])
                else:
                    for g in base_group_names:
                        ig = group_index[g]
                        ydata.append(arr[ig, drop_obs:, vidx])
                        if g in band_groups:
                            comp = band_groups[g]
                            if len(comp) != 2:
                                raise ValueError(
                                    f"Band for '{g}' must have exactly 2 component groups."
                                )
                            for gg in comp:
                                ydata.append(arr[group_index[gg], drop_obs:, vidx])
                ylim = _compute_irf_ylim(ydata, include_zero=zero_line)
            else:
                ylim = None

            if var_ylims is not None and vname in var_ylims:
                ylim = var_ylims[vname]

            # zero line
            if zero_line:
                ax.plot(grid, np.zeros_like(grid, dtype=float), **zero_line_kwargs)

            for line_spec in panel_hlines_norm.get(vname, []):
                y = line_spec["y"]
                hline_kwargs = {**panel_hline_kwargs, **dict(line_spec)}
                hline_kwargs.pop("y", None)
                if "zorder" not in hline_kwargs:
                    hline_kwargs["zorder"] = 0
                ax.axhline(y=y, **hline_kwargs)

            for line_spec in panel_vlines_norm.get(vname, []):
                x = line_spec["x"]
                vline_kwargs = {**panel_vline_kwargs, **dict(line_spec)}
                vline_kwargs.pop("x", None)
                if "zorder" not in vline_kwargs:
                    vline_kwargs["zorder"] = 0
                ax.axvline(x=x, **vline_kwargs)

            # draw lines per (base) group
            if base_group_names is not None:
                for count_group, g in enumerate(base_group_names):
                    ig = group_index[g]
                    color = group_colors.get(g, None)
                    ls = group_styles.get(g, "-")
                    marker = marker_styles.get(g, None) if use_markers else None
                    label = (
                        group_titles.get(g)
                        if (legend_include and g in legend_include)
                        else None
                    )

                    ax.plot(
                        grid,
                        arr[ig, drop_obs:, vidx],
                        linewidth=lw,
                        color=color,
                        linestyle=ls,
                        alpha=alp,
                        marker=marker,
                        mew=mew,
                        markersize=markersize,
                        fillstyle=fillstyle,
                        label=label,
                        markevery=marker_stride,
                    )

                    # bands (two series to fill between)
                    if g in band_groups:
                        comp = band_groups[g]
                        if len(comp) != 2:
                            raise ValueError(
                                f"Band for '{g}' must have exactly 2 component groups."
                            )
                        i0, i1 = (group_index[comp[0]], group_index[comp[1]])
                        y0 = arr[i0, drop_obs:, vidx]
                        y1 = arr[i1, drop_obs:, vidx]
                        band_color = band_colors.get(
                            g, color if color is not None else "gray"
                        )
                        band_alpha = band_alphas.get(g, 0.25)
                        ax.fill_between(
                            grid, y0, y1, color=band_color, alpha=band_alpha
                        )
            else:
                # no named groups; draw group 0
                ax.plot(
                    grid,
                    arr[0, drop_obs:, vidx],
                    linewidth=lw,
                    linestyle="-",
                    alpha=alp,
                )

            # labels & limits
            if var_in_title:
                ax.set_title(title_text, fontsize=smallfont)
            else:
                ax.set_ylabel(title_text, fontsize=smallfont)

            ax.set_xlim(grid.min(), grid.max())
            if ylim is not None:
                ax.set_ylim(*ylim)

            if show_grid:
                ax.grid(True)

            ax.xaxis.set_major_locator(MaxNLocator(nbins=xbins))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=ybins))
            ax.yaxis.set_major_formatter(
                HarmonizedScalarFormatter(
                    useOffset=False,
                    useMathText=True,
                    max_decimals=max_decimals,
                )
            )
            ax.yaxis.get_major_formatter().set_scientific(True)
            ax.yaxis.get_major_formatter().set_powerlimits((-3, 3))

            # page-level title on top row if requested
            if (title_str is not None) and (not var_in_title):
                # top row panels
                n_cols = n_per_row
                if i < n_cols:
                    ax.set_title(title_str, fontsize=bigfont)

            # bottom row: x label
            n_rows = math.ceil(n_this_page / n_per_row)
            last_row_start = (n_rows - 1) * n_per_row
            if i >= last_row_start:
                ax.set_xlabel(x_str, fontsize=smallfont)

        # remove any unused axes on the last page
        for j in range(n_this_page, len(axes)):
            fig.delaxes(axes[j])

        # legend (once per page): collect labeled artists from all visible panels
        # and order group entries before panel reference-line entries.
        group_label_set = set()
        if base_group_names is not None and group_titles is not None and legend_include:
            for g in legend_include:
                if g in group_titles:
                    group_label_set.add(group_titles[g])

        group_legend_items = []
        aux_legend_items = []
        seen_labels = set()
        for ax in axes[:n_this_page]:
            handles, labels = ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                if not label or label.startswith("_") or label in seen_labels:
                    continue
                seen_labels.add(label)
                if label in group_label_set:
                    group_legend_items.append((handle, label))
                else:
                    aux_legend_items.append((handle, label))

        page_items = [*group_legend_items, *aux_legend_items]
        page_handles = [h for h, _ in page_items]
        page_labels = [label for _, label in page_items]

        if add_legend or page_labels:
            # choose a visible axis to anchor the legend bbox if outside
            host_ax = axes[min(n_this_page - 1, len(axes) - 1)]
            if leg_outside:
                lgd = host_ax.legend(
                    page_handles,
                    page_labels,
                    fontsize=smallfont - 2,
                    bbox_to_anchor=(1.5, 1.1),
                )
                save_kwargs = {"bbox_extra_artists": (lgd,), "bbox_inches": "tight"}
            else:
                host_ax.legend(
                    page_handles,
                    page_labels,
                    fontsize=smallfont - 2,
                    loc=legend_loc,
                )
                save_kwargs = {}
        else:
            save_kwargs = {}

        # save this page
        outpath = plot_dir / f"{prefix}_page_{page}{plot_type}"
        fig.savefig(outpath, **save_kwargs)
        plt.close(fig)
        saved_paths.append(outpath)

        total_done += n_this_page
        page += 1

    return saved_paths


def _build_overlay_plot_spec(
    overlay_name: str,
    overlay_style: Optional[str],
    overlay_color: Optional[str],
    overlay_kwargs: Optional[Dict[str, Any]],
    overlay_spec: Optional[PlotStyleSpec],
) -> Dict[str, Any]:
    """
    Build plot styling specifications for overlay data.

    Handles priority resolution: overlay_spec > overlay_kwargs > overlay_style/color > defaults.

    Parameters
    ----------
    overlay_name : str
        Name of the overlay group (used as key in styling dicts).
    overlay_style : str, optional
        Style preset name ('dashdot', 'dashed', 'dotted', 'markers').
    overlay_color : str, optional
        Color for the overlay series.
    overlay_kwargs : dict, optional
        Direct styling kwargs (e.g., {'linestyle': '-.', 'linewidth': 3.0}).
    overlay_spec : PlotStyleSpec, optional
        Full PlotStyleSpec with complete control over styling.

    Returns
    -------
    dict
        Dictionary with 'group_colors', 'group_styles', and 'marker_styles' keys,
        each mapping overlay_name to appropriate styling values.
    """
    result: Dict[str, Any] = {
        "group_colors": {},
        "group_styles": {},
        "marker_styles": {},
    }

    # Priority 1: overlay_spec (full control)
    if overlay_spec is not None:
        if overlay_spec.group_colors and overlay_name in overlay_spec.group_colors:
            result["group_colors"][overlay_name] = overlay_spec.group_colors[
                overlay_name
            ]
        if overlay_spec.group_styles and overlay_name in overlay_spec.group_styles:
            result["group_styles"][overlay_name] = overlay_spec.group_styles[
                overlay_name
            ]
        if overlay_spec.marker_styles and overlay_name in overlay_spec.marker_styles:
            result["marker_styles"][overlay_name] = overlay_spec.marker_styles[
                overlay_name
            ]
        return result

    # Priority 2: overlay_kwargs (direct control)
    if overlay_kwargs is not None:
        # Extract relevant styling from kwargs
        if "color" in overlay_kwargs:
            result["group_colors"][overlay_name] = overlay_kwargs["color"]
        elif overlay_color is not None:
            result["group_colors"][overlay_name] = overlay_color
        else:
            result["group_colors"][overlay_name] = DEFAULT_OVERLAY_COLOR

        if "linestyle" in overlay_kwargs:
            result["group_styles"][overlay_name] = overlay_kwargs["linestyle"]

        if "marker" in overlay_kwargs:
            result["marker_styles"][overlay_name] = overlay_kwargs["marker"]

        # Note: Other kwargs like linewidth, alpha, markersize will be passed
        # through via the main kwargs dict, not through group-specific styling
        return result

    # Priority 3: overlay_style preset + overlay_color
    style_preset = OVERLAY_STYLE_PRESETS.get(
        overlay_style or DEFAULT_OVERLAY_STYLE,
        OVERLAY_STYLE_PRESETS[DEFAULT_OVERLAY_STYLE],
    )

    result["group_colors"][overlay_name] = overlay_color or DEFAULT_OVERLAY_COLOR

    if "linestyle" in style_preset:
        result["group_styles"][overlay_name] = style_preset["linestyle"]

    if "marker" in style_preset:
        result["marker_styles"][overlay_name] = style_preset["marker"]

    return result


_GROUP_STYLE_KEYS = (
    "group_colors",
    "group_styles",
    "marker_styles",
    "group_titles",
    "band_colors",
    "band_alphas",
)


def _expand_group_style_dicts(
    kwargs: Dict[str, Any],
    name_to_parts: Dict[str, tuple],
    style_level: str,
) -> Dict[str, Any]:
    """
    Expand per-group style dicts in kwargs using label decomposition.

    For style_level="full" (default): if a group name has no direct entry,
    fall back to the model label, then the experiment label.

    For style_level="model" or "experiment": use the specified component as
    the lookup key, filling in the group name's entry from that component.

    Parameters
    ----------
    kwargs : dict
        Plot kwargs dict (will not be mutated; a shallow copy is returned).
    name_to_parts : dict
        Mapping from group display name to (model_label, experiment_label).
    style_level : str
        "full", "model", or "experiment".

    Returns
    -------
    dict
        Updated kwargs with expanded style dicts.
    """
    if not name_to_parts:
        return kwargs

    result = dict(kwargs)
    for key in _GROUP_STYLE_KEYS:
        d = result.get(key)
        if not d:
            continue
        expanded = dict(d)
        for name, (model, experiment) in name_to_parts.items():
            if name in expanded:
                continue
            if style_level == "full":
                for fb in [k for k in [model, experiment] if k]:
                    if fb in expanded:
                        expanded[name] = expanded[fb]
                        break
            elif style_level == "model":
                if model and model in expanded:
                    expanded[name] = expanded[model]
            elif style_level == "experiment":
                if experiment and experiment in expanded:
                    expanded[name] = expanded[experiment]
        result[key] = expanded
    return result


def _resolve_deviation_index(
    deviation_from: Union[tuple[str, Optional[str]], str],
    result_names: Sequence[str],
    result_labels: Optional[Sequence[tuple[str, Optional[str]]]],
    n_explicit: int,
) -> int:
    """Resolve a deviation baseline selector to a prepared result index."""
    matches: List[int] = []
    selector_text: str

    if isinstance(deviation_from, tuple):
        selector_text = repr(deviation_from)
        if len(deviation_from) != 2:
            raise ValueError(
                "deviation_from tuple must be (model_label, experiment_label)."
            )
        if result_labels:
            for i, label in enumerate(result_labels):
                if label == deviation_from:
                    matches.append(n_explicit + i)
    elif isinstance(deviation_from, str):
        selector_text = repr(deviation_from)
        matches = [i for i, name in enumerate(result_names) if name == deviation_from]
    else:
        raise TypeError(
            "deviation_from must be a result name string, a "
            "(model_label, experiment_label) tuple, or None."
        )

    if len(matches) == 1:
        return matches[0]

    available_names = ", ".join(repr(name) for name in result_names)
    available_labels = (
        ", ".join(repr(label) for label in result_labels) if result_labels else "none"
    )
    if not matches:
        raise ValueError(
            f"deviation_from={selector_text} did not match a plotted result. "
            f"Available result_names: [{available_names}]. "
            f"Available result_labels: [{available_labels}]."
        )
    raise ValueError(
        f"deviation_from={selector_text} matched multiple plotted results. "
        "Use unique result_names or a unique (model_label, experiment_label) tuple."
    )


def _append_deviation_suffix(
    result_names: Sequence[str],
    *,
    overlay_name: str,
    overlay_data: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]],
    deviation_label_suffix: Optional[str],
) -> List[str]:
    """Append a display suffix to non-overlay deviation labels when requested."""
    if not deviation_label_suffix:
        return list(result_names)

    overlay_idx = len(result_names) - 1 if overlay_data is not None else None
    suffix = str(deviation_label_suffix)
    labels = []
    for idx, name in enumerate(result_names):
        if idx == overlay_idx and name == overlay_name:
            labels.append(name)
        else:
            labels.append(f"{name}{suffix}")
    return labels


def _resolve_deviation_var_indices(
    var_names: Sequence[str],
    *,
    deviation_include_vars: Optional[Sequence[str]],
    deviation_exclude_vars: Optional[Sequence[str]],
) -> List[int]:
    """Resolve selective deviation variables to prepared path column indices."""
    include_vars = list(deviation_include_vars or [])
    exclude_vars = list(deviation_exclude_vars or [])

    if include_vars and exclude_vars:
        raise ValueError(
            "Provide either deviation_include_vars or deviation_exclude_vars, not both."
        )

    available = list(var_names)
    available_set = set(available)
    if include_vars:
        missing = [name for name in include_vars if name not in available_set]
        if missing:
            warnings.warn(
                f"deviation_include_vars entries {missing} are not present in "
                f"prepared variables and will be ignored. Available variables: "
                f"{available}.",
                UserWarning,
                stacklevel=2,
            )
        selected = [name for name in include_vars if name in available_set]
    elif exclude_vars:
        exclude_set = set(exclude_vars)
        selected = [name for name in available if name not in exclude_set]
    else:
        selected = available

    return [available.index(name) for name in selected]


def _alias_group_names_in_kwargs(
    kwargs: Dict[str, Any],
    name_aliases: Mapping[str, str],
) -> Dict[str, Any]:
    """Preserve styling keyed by original group names after display renaming."""
    if not name_aliases:
        return kwargs

    result = dict(kwargs)
    for key in _GROUP_STYLE_KEYS:
        d = result.get(key)
        if not d:
            continue
        expanded = dict(d)
        for old_name, new_name in name_aliases.items():
            if old_name in expanded and new_name not in expanded:
                expanded[new_name] = expanded[old_name]
        result[key] = expanded

    for key in ("legend_include", "legend_exclude"):
        names = result.get(key)
        if names is not None:
            result[key] = [name_aliases.get(name, name) for name in names]

    band_groups = result.get("band_groups")
    if band_groups:
        expanded_bands = dict(band_groups)
        for old_name, groups in band_groups.items():
            new_name = name_aliases.get(old_name, old_name)
            new_groups = [name_aliases.get(group, group) for group in groups]
            if new_name not in expanded_bands:
                expanded_bands[new_name] = new_groups
        result["band_groups"] = expanded_bands

    return result


def _apply_deviation(
    prep,
    *,
    deviation_from,
    result_labels,
    n_explicit: int,
    name_to_parts: Dict[str, tuple],
    overlay_data,
    overlay_name: str,
    deviation_include_vars=None,
    deviation_exclude_vars=None,
    deviation_apply_to_overlay: bool = True,
    plot_deviation_baseline: bool = True,
    deviation_label_suffix: Optional[str] = None,
) -> tuple[Dict[str, tuple], Dict[str, str]]:
    """
    Turn prepared paths into deviations from one result (in place on ``prep``).

    Shared by ``plot_deterministic_results`` and ``FigureSpec.save_stats_tex``
    so exported statistics match the plotted values.

    Returns
    -------
    name_to_parts : dict
        Re-keyed to the final result names.
    deviation_name_aliases : dict
        Original result name -> final (possibly suffixed) name.
    """
    original_result_names = list(prep.result_names)
    baseline_idx = _resolve_deviation_index(
        deviation_from=deviation_from,
        result_names=original_result_names,
        result_labels=result_labels,
        n_explicit=n_explicit,
    )
    deviation_var_indices = _resolve_deviation_var_indices(
        prep.var_names,
        deviation_include_vars=deviation_include_vars,
        deviation_exclude_vars=deviation_exclude_vars,
    )

    original_path_vals = np.array(prep.path_vals, copy=True)
    path_vals = np.array(original_path_vals, copy=True)
    selected_vals = np.take(original_path_vals, deviation_var_indices, axis=2)
    baseline = np.take(
        original_path_vals[baseline_idx : baseline_idx + 1, :, :],
        deviation_var_indices,
        axis=2,
    )
    path_vals[:, :, deviation_var_indices] = selected_vals - baseline

    overlay_idx = len(original_result_names) - 1 if overlay_data is not None else None
    if (
        overlay_idx is not None
        and not deviation_apply_to_overlay
        and overlay_idx != baseline_idx
    ):
        path_vals[overlay_idx, :, :] = original_path_vals[overlay_idx, :, :]

    keep_indices = list(range(len(original_result_names)))
    if not plot_deviation_baseline:
        keep_indices = [i for i in keep_indices if i != baseline_idx]
        path_vals = path_vals[keep_indices, :, :]

    kept_original_names = [original_result_names[i] for i in keep_indices]
    final_result_names = _append_deviation_suffix(
        kept_original_names,
        overlay_name=overlay_name,
        overlay_data=overlay_data,
        deviation_label_suffix=deviation_label_suffix,
    )
    deviation_name_aliases = dict(zip(kept_original_names, final_result_names))

    old_name_to_parts = dict(name_to_parts)
    name_to_parts = {
        final_name: old_name_to_parts[old_name]
        for old_name, final_name in zip(kept_original_names, final_result_names)
        if old_name in old_name_to_parts
    }

    prep.path_vals = path_vals
    prep.result_names = final_result_names
    return name_to_parts, deviation_name_aliases


def plot_deterministic_results(
    results: Optional[Sequence[Union["DeterministicResult", "SequenceResult"]]] = None,
    include_list: Optional[Sequence[str]] = None,
    plot_dir: Optional[Union[str, Path]] = None,
    subdir_name: Optional[str] = None,
    *,
    T_max: Optional[int] = None,
    series_transforms: Optional[
        Mapping[str, Union[SeriesTransform, Mapping[str, Any]]]
    ] = None,
    overlay_series_transforms: Optional[
        Mapping[str, Union[SeriesTransform, Mapping[str, Any]]]
    ] = None,
    result_labels: Optional[Sequence[tuple[str, Optional[str]]]] = None,
    result_kind: str = "sequence",
    save_dir: Optional[Union[str, Path]] = None,
    result_names: Optional[Sequence[str]] = None,
    prefix: str = "results",
    plot_type: str = "pdf",
    title_str: Optional[str] = None,
    x_str: str = "Period",
    plot_spec: Optional[PlotStyleSpec] = None,
    overlay_data: Optional[Union[np.ndarray, Mapping[str, np.ndarray]]] = None,
    overlay_var_names: Optional[Sequence[str]] = None,
    overlay_name: str = "Data",
    overlay_date_zero=None,
    overlay_aliases: Optional[Mapping[str, str]] = None,
    overlay_style: Optional[str] = None,
    overlay_color: Optional[str] = None,
    overlay_kwargs: Optional[Dict[str, Any]] = None,
    overlay_spec: Optional[PlotStyleSpec] = None,
    style_level: str = "full",
    var_ylims: Optional[Dict[str, tuple[float, float]]] = None,
    deviation_from: Optional[Union[tuple[str, Optional[str]], str]] = None,
    deviation_apply_to_overlay: bool = True,
    deviation_label_suffix: Optional[str] = None,
    plot_deviation_baseline: bool = True,
    deviation_include_vars: Optional[Sequence[str]] = None,
    deviation_exclude_vars: Optional[Sequence[str]] = None,
    save_csv: bool = True,
    csv_filename: Optional[Union[str, Path]] = None,
    **kwargs,
) -> List[Path]:
    """
    Plot a list of DeterministicResult or SequenceResult objects.

    For each SequenceResult, the regimes are spliced together into a continuous
    DeterministicResult before plotting. The variable names across all results
    are harmonized; if a variable is missing in a particular result, its values
    are filled with NaN.

    Parameters
    ----------
    results : Sequence[DeterministicResult | SequenceResult], optional
        List of result objects to plot. SequenceResult objects will be spliced
        into DeterministicResult objects using the splice method.
    result_labels : Sequence[tuple[str, Optional[str]]], optional
        List of (model_label, experiment_label) pairs to load and plot. Loaded
        results are appended after any explicit ``results``.
    result_kind : str, default "sequence"
        Type of labeled results to load: "sequence", "linear_sequence", or
        "deterministic".
    style_level : str, default "full"
        Controls which part of the label is used as the key when looking up
        per-group styles (group_colors, group_styles, etc.) from result_labels.
        "full" uses the combined "model_experiment" name and falls back to
        "model" then "experiment" if not found. "model" uses only the model
        label as the key. "experiment" uses only the experiment label.
        Only applies to results loaded via result_labels.
    save_dir : str or Path, optional
        Base directory used to load labeled results. Defaults to settings.
    include_list : Sequence[str], optional
        List of variable names to plot. Variables not present in a result will
        be filled with NaN. If None, defaults to all variables present in
        the results.
    plot_dir : str or Path, optional
        Directory where plot files will be saved. If None, defaults to a
        subdirectory called "deterministic" inside the plot_dir specified
        in Settings. A label-based subdirectory is appended to the base
        directory (whether defaulted or user-provided).
    subdir_name : str, optional
        Subdirectory name appended to the base plot directory. Defaults to a
        label-derived name when not provided.
    T_max : int, optional
        Maximum number of time periods to include when splicing SequenceResult
        objects. If None, SequenceResults use a default computed from their
        regime structure (full splice length), and the final plot uses the
        minimum path length across all processed results.
    series_transforms : dict[str, SeriesTransform or dict], optional
        Per-series transform specifications keyed by series name (or glob
        pattern such as ``"log_*"``; exact names win) for model
        results. Applies across UX, Z, and Y names for each result, including
        log-to-level conversion, deviations from a base period, and first
        differences.
    overlay_series_transforms : dict[str, SeriesTransform or dict], optional
        Per-series transform specifications applied only to the overlay result.
        When omitted, overlays inherit ``series_transforms`` for backward
        compatibility. ``"no_diff"`` applies ``series_transforms`` with
        differencing turned off, for data already in deviations.
    result_names : Sequence[str], optional
        Names for each result (used in legends). If None, defaults to
        explicit "Result {i}" entries followed by label-derived names
        for any ``result_labels``.
    prefix : str, default "results"
        Filename prefix for the saved plots.
    plot_type : str, default "pdf"
        File extension for saved plots (e.g., "png", "pdf").
    title_str : str, optional
        Title string to display on plots.
    x_str : str, default "Period"
        Label for the x-axis.
    plot_spec : PlotStyleSpec, optional
        Bundle of plot styling options passed through to plot_paths, plus
        optional series_transforms when not provided directly.
    overlay_data : DataFrame, np.ndarray or dict[str, np.ndarray], optional
        External data to overlay on plots (e.g., empirical data for comparison).
        A date-indexed DataFrame (see ``overlay_date_zero``), a 2D array of
        shape (n_periods, n_vars), or a dict mapping variable names to 1D
        arrays. When provided, this data is converted to a
        DeterministicResult and appended to the results list with special styling.
    overlay_var_names : Sequence[str], optional
        Variable names for overlay_data when it's an array. Required if
        overlay_data is an array; ignored if it's a dict.
    overlay_name : str, default "Data"
        Name for the overlay series (used in legends).
    overlay_date_zero : date-like, optional
        For a date-indexed DataFrame ``overlay_data``: the index label of the
        row aligned with path row 0 (the initial state; impact is row 1).
        Must match exactly one row. Default: the first row.
    overlay_aliases : dict, optional
        ``{model_variable: data_column}`` for series named differently in the
        data (DataFrame or dict overlays).
    overlay_style : str, optional
        Style preset for overlay: 'dashdot' (default), 'dashed', 'dotted', or
        'markers'. Determines linestyle and marker behavior.
    overlay_color : str, optional
        Color for overlay series. Defaults to 'black'.
    overlay_kwargs : dict, optional
        Direct styling kwargs for overlay (e.g., {'linestyle': '-.', 'linewidth':
        3.0, 'alpha': 0.8}). Has higher priority than overlay_style/overlay_color.
    overlay_spec : PlotStyleSpec, optional
        Full PlotStyleSpec control for overlay styling. Has highest priority, overriding
        all other overlay styling parameters.
    deviation_from : tuple[str, str | None] or str, optional
        Result to use as the deviation baseline. Tuples match loaded
        ``(model_label, experiment_label)`` pairs; strings match prepared
        ``result_names``. Subtraction happens after all series transforms.
    deviation_apply_to_overlay : bool, default True
        Whether overlay data should also be plotted relative to the selected
        deviation baseline.
    deviation_label_suffix : str, optional
        Suffix appended to non-overlay result labels when deviation plotting is
        active. Labels are unchanged by default.
    plot_deviation_baseline : bool, default True
        Whether to include the selected baseline result as a zero path.
    deviation_include_vars : Sequence[str], optional
        Prepared variable names to plot in deviations. When omitted or empty,
        all prepared variables are eligible unless ``deviation_exclude_vars`` is
        provided.
    deviation_exclude_vars : Sequence[str], optional
        Prepared variable names to leave in original units/levels when plotting
        deviations. Cannot be combined with nonempty ``deviation_include_vars``.
    save_csv : bool, default True
        Whether to save the plotted values as a tidy long-form CSV file.
    csv_filename : str or Path, optional
        CSV filename to write. Relative paths are resolved inside the plot
        directory. Defaults to ``f"{prefix}.csv"``.
    **kwargs
        Additional keyword arguments passed to plot_paths.

    Returns
    -------
    list[Path]
        Paths to the saved plot files.

    Raises
    ------
    ValueError
        If results is empty, if overlay_data is an array but overlay_var_names
        is not provided, or if arrays in overlay_data dict have inconsistent lengths.

    Examples
    --------
    >>> from equilibrium.plot import plot_deterministic_results
    >>> from equilibrium.solvers.results import DeterministicResult, SequenceResult
    >>> # Plot deterministic results with defaults (all variables, default plot_dir)
    >>> paths = plot_deterministic_results([det_result1, det_result2])
    >>> # Plot with specific variables and custom directory
    >>> paths = plot_deterministic_results(
    ...     [det_result1, det_result2],
    ...     include_list=["consumption", "output"],
    ...     plot_dir="/tmp/plots",
    ...     result_names=["Baseline", "Alternative"],
    ... )
    >>> # Plot sequence results (will be spliced automatically)
    >>> paths = plot_deterministic_results(
    ...     [seq_result],
    ...     include_list=["consumption", "output"],
    ...     plot_dir="/tmp/plots",
    ...     T_max=100,
    ... )
    >>> # Overlay empirical data (default style: black dash-dot line)
    >>> empirical = {'consumption': np.array([...]), 'output': np.array([...])}
    >>> paths = plot_deterministic_results(
    ...     [simulation_result],
    ...     overlay_data=empirical,
    ...     overlay_name="Empirical Data",
    ...     result_names=["Model"],
    ... )
    >>> # Overlay with custom styling via kwargs
    >>> paths = plot_deterministic_results(
    ...     [simulation_result],
    ...     overlay_data=empirical,
    ...     overlay_name="Data",
    ...     overlay_kwargs={'linestyle': ':', 'linewidth': 2.5, 'color': 'red'},
    ... )
    >>> # Overlay with style presets
    >>> paths = plot_deterministic_results(
    ...     [simulation_result],
    ...     overlay_data=data_array,
    ...     overlay_var_names=['c', 'y', 'k'],
    ...     overlay_style='markers',  # or 'dashed', 'dotted', 'dashdot'
    ...     overlay_color='navy',
    ... )
    >>> # Overlay standalone (no simulation results)
    >>> paths = plot_deterministic_results(
    ...     overlay_data=empirical,
    ...     overlay_name="Historical Data",
    ... )
    """
    # Import here to avoid circular imports
    from ..settings import get_settings
    from .preparation import prepare_deterministic_paths

    # Extract label_parts for plot_dir construction
    label_parts: List[str] = []
    if result_labels:
        for model_label, experiment_label in result_labels:
            label_str = (
                f"{model_label}_{experiment_label}" if experiment_label else model_label
            )
            label_parts.append(label_str)

    # Merge series_transforms from plot_spec if not provided directly
    if series_transforms is None and plot_spec is not None:
        series_transforms = plot_spec.series_transforms

    # Prepare deterministic paths using the extracted preparation function
    prep = prepare_deterministic_paths(
        results=results,
        include_list=include_list,
        T_max=T_max,
        series_transforms=series_transforms,
        overlay_series_transforms=overlay_series_transforms,
        result_labels=result_labels,
        result_kind=result_kind,
        save_dir=save_dir,
        result_names=result_names,
        overlay_data=overlay_data,
        overlay_var_names=overlay_var_names,
        overlay_name=overlay_name,
        overlay_date_zero=overlay_date_zero,
        overlay_aliases=overlay_aliases,
    )

    # Build name_to_parts for style fallback/level resolution. Label-loaded
    # results occupy positions [n_explicit : n_explicit + n_labeled].
    original_result_names = list(prep.result_names)
    n_explicit = len(results) if results else 0
    name_to_parts: Dict[str, tuple] = {}
    if result_labels:
        for i, (model_label, experiment_label) in enumerate(result_labels):
            name = original_result_names[n_explicit + i]
            name_to_parts[name] = (model_label, experiment_label)

    deviation_name_aliases: Dict[str, str] = {}
    if deviation_from is not None:
        name_to_parts, deviation_name_aliases = _apply_deviation(
            prep,
            deviation_from=deviation_from,
            result_labels=result_labels,
            n_explicit=n_explicit,
            name_to_parts=name_to_parts,
            overlay_data=overlay_data,
            overlay_name=overlay_name,
            deviation_include_vars=deviation_include_vars,
            deviation_exclude_vars=deviation_exclude_vars,
            deviation_apply_to_overlay=deviation_apply_to_overlay,
            plot_deviation_baseline=plot_deviation_baseline,
            deviation_label_suffix=deviation_label_suffix,
        )

    # Build overlay styling specification if overlay was provided
    if overlay_data is not None:
        overlay_style_spec = _build_overlay_plot_spec(
            overlay_name=overlay_name,
            overlay_style=overlay_style,
            overlay_color=overlay_color,
            overlay_kwargs=overlay_kwargs,
            overlay_spec=overlay_spec,
        )

        # Merge overlay styling with existing plot_spec
        if plot_spec is not None:
            # Convert plot_spec to kwargs and merge with overlay styling
            plot_spec_kwargs = plot_spec.to_kwargs()

            # Merge group_colors
            if "group_colors" in plot_spec_kwargs or overlay_style_spec["group_colors"]:
                existing_colors = plot_spec_kwargs.get("group_colors", {}) or {}
                plot_spec_kwargs["group_colors"] = {
                    **existing_colors,
                    **overlay_style_spec["group_colors"],
                }

            # Merge group_styles
            if "group_styles" in plot_spec_kwargs or overlay_style_spec["group_styles"]:
                existing_styles = plot_spec_kwargs.get("group_styles", {}) or {}
                plot_spec_kwargs["group_styles"] = {
                    **existing_styles,
                    **overlay_style_spec["group_styles"],
                }

            # Merge marker_styles
            if (
                "marker_styles" in plot_spec_kwargs
                or overlay_style_spec["marker_styles"]
            ):
                existing_markers = plot_spec_kwargs.get("marker_styles", {}) or {}
                plot_spec_kwargs["marker_styles"] = {
                    **existing_markers,
                    **overlay_style_spec["marker_styles"],
                }

            # Update kwargs with merged plot_spec
            kwargs = {**plot_spec_kwargs, **kwargs}
            # Set plot_spec to None since we've merged it into kwargs
            plot_spec = None
        else:
            # No existing plot_spec, just add overlay styling to kwargs
            for key, value in overlay_style_spec.items():
                if value:  # Only add non-empty dicts
                    if key in kwargs:
                        # Merge with existing kwargs
                        kwargs[key] = {**kwargs[key], **value}
                    else:
                        kwargs[key] = value

    # Set default plot_dir from Settings
    if subdir_name is not None:
        subdir_name = str(subdir_name).strip() or None

    if plot_dir is None:
        settings = get_settings()
        base_plot_dir = settings.paths.plot_dir / "deterministic"
    else:
        base_plot_dir = Path(plot_dir)

    _label_info_to_write: Optional[str] = None
    if subdir_name is None:
        if label_parts:
            candidate = "_".join(label_parts)
        else:
            candidate = "_default"
        if result_kind != "sequence":
            candidate = f"{candidate}_{result_kind}"
        if len(candidate) > 250:
            from ..utils.io import _sha1

            subdir_name = f"plots_{_sha1(candidate)}"
            _label_info_to_write = candidate
        else:
            subdir_name = candidate

    plot_dir = base_plot_dir / subdir_name if subdir_name else base_plot_dir

    if _label_info_to_write is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        (plot_dir / "_plot_label_info.txt").write_text(_label_info_to_write)

    # Call plot_paths with the prepared data
    plot_kwargs = plot_spec.to_kwargs() if plot_spec is not None else {}
    if var_ylims is not None:
        kwargs["var_ylims"] = var_ylims
    aliased_kwargs = _alias_group_names_in_kwargs(
        {**plot_kwargs, **kwargs}, deviation_name_aliases
    )
    merged_kwargs = _expand_group_style_dicts(
        aliased_kwargs, name_to_parts, style_level
    )
    merged_kwargs.pop("save_csv", None)
    merged_kwargs.pop("csv_filename", None)

    # plot_paths labels a line only if its group has a title. Project title
    # tables rarely list the overlay, so give it its own name unless the caller
    # titled it (hide it with legend_exclude instead).
    titles = merged_kwargs.get("group_titles")
    if overlay_data is not None and isinstance(titles, Mapping):
        overlay_group = prep.result_names[-1]
        if overlay_group not in titles:
            merged_kwargs["group_titles"] = {**titles, overlay_group: overlay_name}

    return plot_paths(
        path_vals=prep.path_vals,
        full_list=prep.var_names,
        include_list=prep.var_names,
        title_str=title_str,
        x_str=x_str,
        prefix=prefix,
        group_names=prep.result_names,
        plot_dir=plot_dir,
        plot_type=plot_type,
        save_csv=save_csv,
        csv_filename=csv_filename,
        **merged_kwargs,
    )


def plot_model_irfs(
    models: Optional[Sequence["Model"]] = None,
    shock: Optional[str] = None,
    shocks: Optional[Sequence[str]] = None,
    include_list: Optional[Sequence[str]] = None,
    plot_dir: Optional[Union[str, Path]] = None,
    *,
    model_labels: Optional[Sequence[str]] = None,
    save_dir: Optional[Union[str, Path]] = None,
    model_names: Optional[Sequence[str]] = None,
    prefix: Optional[str] = None,
    plot_type: str = "pdf",
    title_str: Optional[str] = None,
    show_title: bool = True,
    x_str: str = "Period",
    n_periods: Optional[int] = None,
    shock_size: Union[float, dict[str, float]] = 1.0,
    plot_spec: Optional[PlotStyleSpec] = None,
    save_csv: bool = True,
    csv_filename: Optional[Union[str, Path]] = None,
    **kwargs,
) -> List[Path]:
    """
    Plot impulse response functions from multiple Model objects for multiple shocks.

    If a shock is not present in a model's exog_list, NaN values are used for
    that model's IRFs.

    Parameters
    ----------
    models : Sequence[Model], optional
        List of Model objects to plot IRFs from. Each model must have been
        linearized with ``model.linearize()`` and have IRFs computed via
        ``model.compute_linear_irfs()``.
    model_labels : Sequence[str], optional
        Model labels to load IRFs from disk and plot. Used when ``models`` is
        not provided.
    save_dir : str or Path, optional
        Base directory used to load labeled IRFs. Defaults to settings.
    shock : str, optional
        Name of a single exogenous shock to plot IRFs for. Cannot be used
        together with ``shocks``.
    shocks : Sequence[str], optional
        List of exogenous shock names to plot IRFs for. If both ``shock`` and
        ``shocks`` are None, defaults to the union of all shocks (exog_list)
        from all models. Cannot be used together with ``shock``.
    include_list : Sequence[str], optional
        List of variable names to plot. Variables not present in a model will
        be filled with NaN. If None, defaults to all variables present in
        the first model.
    plot_dir : str or Path, optional
        Directory where plot files will be saved. If None, defaults to
        ``settings.paths.plot_dir / "irfs" / "{sorted_model_labels}"`` where
        model labels are sorted alphabetically and joined with underscores.
    model_names : Sequence[str], optional
        Names for each model (used in legends). If None, uses each model's
        ``label`` attribute.
    prefix : str, optional
        Filename prefix for the saved plots. If None, defaults to
        "irf_to_{shock}" for each shock.
    plot_type : str, default "pdf"
        File extension for saved plots (e.g., "png", "pdf").
    title_str : str, optional
        Title string to display on plots. If None, defaults to
        "Impulse Response to {shock}" for each shock. Supports ``{shock}``
        placeholder for substitution with the shock label.
    show_title : bool, default True
        If False, suppresses the plot title entirely regardless of
        ``title_str``.
    x_str : str, default "Period"
        Label for the x-axis.
    n_periods : int, optional
        Number of periods to plot. If None, uses the minimum IRF horizon
        across all models.
    shock_size : float or dict[str, float], default 1.0
        Scaling factor(s) applied to the IRFs before plotting. If a float,
        the same size is used for all shocks. If a dict, maps shock names
        to their sizes. For shocks not in the dict, defaults to the shock's
        standard deviation from the first model's parameters (SIG_<shock>).
    plot_spec : PlotStyleSpec, optional
        Bundle of plot styling options passed through to plot_paths.
    save_csv : bool, default True
        Whether to save the plotted values as tidy long-form CSV files.
    csv_filename : str or Path, optional
        CSV filename to write. Relative paths are resolved inside the plot
        directory. Only use with a single shock; otherwise each shock uses its
        own ``prefix``-derived filename.
    **kwargs
        Additional keyword arguments passed to plot_paths.

    Returns
    -------
    list[Path]
        Paths to all saved plot files across all shocks.

    Raises
    ------
    ValueError
        If models/model_labels is empty, if both shock and shocks are provided,
        or if model_names length doesn't match models length.
    RuntimeError
        If any model has not been linearized or lacks computed IRFs.

    Examples
    --------
    >>> from equilibrium import Model
    >>> from equilibrium.plot import plot_model_irfs
    >>> # Assume model1 and model2 are set up and linearized
    >>> model1.linearize()
    >>> model1.compute_linear_irfs(50)
    >>> model2.linearize()
    >>> model2.compute_linear_irfs(50)
    >>> # Plot IRFs for both models responding to all shocks
    >>> paths = plot_model_irfs(
    ...     [model1, model2],
    ...     include_list=["consumption", "output"],
    ...     model_names=["Baseline", "Alternative"],
    ... )
    >>> # Plot IRFs for a single shock
    >>> paths = plot_model_irfs(
    ...     [model1, model2],
    ...     shock="Z_til",
    ...     include_list=["consumption", "output"],
    ...     model_names=["Baseline", "Alternative"],
    ... )
    >>> # Plot IRFs for specific shocks
    >>> paths = plot_model_irfs(
    ...     [model1, model2],
    ...     shocks=["Z_til", "G_til"],
    ...     include_list=["consumption", "output"],
    ...     model_names=["Baseline", "Alternative"],
    ... )
    """
    # Import here to avoid circular imports
    from ..model.model import Model
    from ..settings import get_settings
    from ..utils.io import load_model_irfs

    if models is None:
        models = []

    if model_labels and models:
        raise ValueError("Provide either models or model_labels, not both.")

    # Handle backward compatibility: shock (singular) vs shocks (plural)
    if shock is not None and shocks is not None:
        raise ValueError(
            "Cannot specify both 'shock' and 'shocks' parameters. "
            "Use 'shock' for a single shock or 'shocks' for multiple shocks."
        )

    if shock is not None:
        # Single shock provided
        shocks = [shock]

    plot_kwargs = plot_spec.to_kwargs() if plot_spec is not None else {}
    merged_kwargs = {**plot_kwargs, **kwargs}
    merged_kwargs.pop("save_csv", None)
    merged_kwargs.pop("csv_filename", None)
    if "announce_dir" not in merged_kwargs:
        merged_kwargs["announce_dir"] = False

    if not models and not model_labels:
        raise ValueError("models must be a non-empty sequence")

    irf_dicts: List[dict[str, IrfResult]] = []
    default_names: List[str]
    shock_size_for_results: Union[float, dict[str, float]] = shock_size

    if model_labels:
        default_names = list(model_labels)
        if plot_dir is None:
            settings = get_settings()
            sorted_labels = sorted(model_labels)
            subdir_name = "_".join(sorted_labels)
            plot_dir = settings.paths.plot_dir / "irfs" / subdir_name
        irf_dicts = [
            load_model_irfs(label, save_dir=save_dir) for label in model_labels
        ]
    else:
        # Validate all inputs are Model objects
        for i, model in enumerate(models):
            if not isinstance(model, Model):
                raise TypeError(
                    f"Model at index {i} has unsupported type {type(model).__name__}. "
                    "Expected Model."
                )

        # Validate each model has been linearized and has IRFs
        for i, model in enumerate(models):
            if model.linear_mod is None:
                raise RuntimeError(
                    f"Model at index {i} (label='{model.label}') has not been linearized. "
                    "Call model.linearize() first."
                )
            if model.linear_mod.irfs is None:
                raise RuntimeError(
                    f"Model at index {i} (label='{model.label}') has no computed IRFs. "
                    "Call model.compute_linear_irfs() first."
                )

        # Determine shocks to plot for sizing defaults
        shocks_for_sizes = list(shocks) if shocks is not None else None
        if shocks_for_sizes is None:
            shocks_for_sizes = []
            for model in models:
                for shock_name in model.exog_list:
                    if shock_name not in shocks_for_sizes:
                        shocks_for_sizes.append(shock_name)

        if not shocks_for_sizes:
            raise ValueError(
                "No shocks found. Either specify shock/shocks parameter or ensure models have exog_list."
            )

        shocks = shocks_for_sizes

        # Build shock_sizes dict
        if isinstance(shock_size, dict):
            shock_sizes = shock_size.copy()
        else:
            # If shock_size is a float, use it for all shocks
            shock_sizes = {}

        # For any shock not in shock_sizes, default to SIG_<shock> from first model
        for shock_name in shocks_for_sizes:
            if shock_name not in shock_sizes:
                # Try to get SIG_<shock> from the first model's params
                sig_key = f"SIG_{shock_name}"
                if hasattr(models[0], "params") and sig_key in models[0].params:
                    shock_sizes[shock_name] = models[0].params[sig_key]
                else:
                    # Fall back to 1.0 if SIG_<shock> not found
                    shock_sizes[shock_name] = (
                        shock_size if isinstance(shock_size, float) else 1.0
                    )

        shock_size_for_results = shock_sizes

        default_names = [model.label for model in models]

        # Set default plot_dir from Settings with subdirectory based on model labels
        if plot_dir is None:
            settings = get_settings()
            # Create subdirectory name from sorted model labels to avoid file congestion
            sorted_labels = sorted(model.label for model in models)
            subdir_name = "_".join(sorted_labels)
            plot_dir = settings.paths.plot_dir / "irfs" / subdir_name

        # Set default include_list to first model's variables if not provided
        if include_list is None:
            include_list = list(models[0].all_vars)

        # Convert Model objects to IrfResult dicts
        for model in models:
            irf_dicts.append(model.linear_mod.get_irf_dict())

    if model_names is None:
        model_names = default_names
    elif len(model_names) != len(irf_dicts):
        raise ValueError(
            f"model_names length ({len(model_names)}) must match "
            f"models length ({len(irf_dicts)})"
        )

    print(f"Saving plots to: {Path(plot_dir).resolve()}")

    # Plot each shock using plot_irf_results
    return plot_irf_results(
        irf_results=irf_dicts,
        include_list=include_list,
        plot_dir=plot_dir,
        result_names=list(model_names),
        shocks=shocks,
        prefix=prefix,
        plot_type=plot_type,
        title_str=title_str,
        show_title=show_title,
        x_str=x_str,
        n_periods=n_periods,
        shock_size=shock_size_for_results,
        save_csv=save_csv,
        csv_filename=csv_filename,
        **merged_kwargs,
    )


def plot_irf_results(
    irf_results: Optional[
        dict[str, "IrfResult"] | Sequence[dict[str, "IrfResult"]]
    ] = None,
    include_list: Optional[Sequence[str]] = None,
    plot_dir: Optional[Union[str, Path]] = None,
    *,
    model_labels: Optional[Sequence[str]] = None,
    save_dir: Optional[Union[str, Path]] = None,
    result_names: Optional[Sequence[str]] = None,
    shocks: Optional[Sequence[str]] = None,
    prefix: Optional[str] = None,
    plot_type: str = "pdf",
    title_str: Optional[str] = None,
    show_title: bool = True,
    x_str: str = "Period",
    n_periods: Optional[int] = None,
    shock_size: Union[float, dict[str, float]] = 1.0,
    save_csv: bool = True,
    csv_filename: Optional[Union[str, Path]] = None,
    **kwargs,
) -> List[Path]:
    """
    Plot impulse response functions from IrfResult dictionaries.

    This function accepts either a single dict of IrfResults (for one model) or
    a sequence of dicts (for multiple models), and plots the IRFs for each shock.

    Parameters
    ----------
    irf_results : dict[str, IrfResult] or Sequence[dict[str, IrfResult]], optional
        IRF results to plot. Can be a single dictionary mapping shock names to
        IrfResults (for one model), or a sequence of such dictionaries (for
        multiple models to compare).
    model_labels : Sequence[str], optional
        Model labels to load IRFs from disk and plot. Loaded results are
        appended after any explicit ``irf_results``.
    save_dir : str or Path, optional
        Base directory used to load labeled IRFs. Defaults to settings.
    include_list : Sequence[str], optional
        List of variable names to plot. Variables not present in a result will
        be filled with NaN. If None, defaults to all variables present in the
        first result (UX, Y, and exogenous variables).
    plot_dir : str or Path, optional
        Directory where plot files will be saved. If None, defaults to a
        subdirectory called "irfs" inside the plot_dir specified in Settings.
    result_names : Sequence[str], optional
        Names for each set of results (used in legends when multiple dicts are
        provided). If None, defaults to explicit "Result {i}" entries followed
        by model labels for any ``model_labels``.
    shocks : Sequence[str], optional
        List of shock names to plot. If None, plots all shocks present in any
        result dict.
    prefix : str, optional
        Filename prefix for the saved plots. If None, defaults to
        "irf_to_{shock}" for each shock.
    plot_type : str, default "pdf"
        File extension for saved plots (e.g., "png", "pdf").
    title_str : str, optional
        Title string template to display on plots. If None, defaults to
        "Impulse Response to {shock}". Supports ``{shock}`` placeholder for
        substitution with the shock label.
    show_title : bool, default True
        If False, suppresses the plot title entirely regardless of
        ``title_str``.
    x_str : str, default "Period"
        Label for the x-axis.
    n_periods : int, optional
        Number of periods to plot. If None, uses the minimum IRF horizon
        across all results.
    shock_size : float or dict[str, float], default 1.0
        Scaling factor(s) applied to the IRFs before plotting. If a float,
        the same size is used for all shocks. If a dict, maps shock names
        to their sizes. For shocks not in the dict, defaults to 1.0.
    save_csv : bool, default True
        Whether to save the plotted values as tidy long-form CSV files.
    csv_filename : str or Path, optional
        CSV filename to write. Relative paths are resolved inside the plot
        directory. Only use with a single shock; otherwise each shock uses its
        own ``prefix``-derived filename.
    **kwargs
        Additional keyword arguments passed to plot_paths.

    Returns
    -------
    list[Path]
        Paths to all saved plot files across all shocks.

    Raises
    ------
    ValueError
        If irf_results is empty, if result_names length doesn't match number
        of result dicts, or if no shocks are found.

    Examples
    --------
    >>> from equilibrium import Model
    >>> from equilibrium.plot import plot_irf_results
    >>> # Compute IRFs for a model
    >>> model.linearize()
    >>> irf_dict = model.compute_linear_irfs(50)
    >>> # Plot all IRFs
    >>> paths = plot_irf_results(irf_dict, include_list=["c", "k", "y"])
    >>> # Compare IRFs from two models
    >>> irf_dict1 = model1.compute_linear_irfs(50)
    >>> irf_dict2 = model2.compute_linear_irfs(50)
    >>> paths = plot_irf_results(
    ...     [irf_dict1, irf_dict2],
    ...     include_list=["c", "k"],
    ...     result_names=["Baseline", "Alternative"],
    ... )
    """
    from ..settings import get_settings
    from ..solvers.results import IrfResult
    from ..utils.io import load_model_irfs

    irf_dicts: List[dict[str, IrfResult]] = []
    auto_names: List[str] = []

    if irf_results is not None:
        if isinstance(irf_results, dict):
            irf_dicts = [irf_results]
        else:
            irf_dicts = list(irf_results)
        auto_names.extend([f"Result {i}" for i in range(len(irf_dicts))])

    if model_labels:
        for label in model_labels:
            irf_dicts.append(load_model_irfs(label, save_dir=save_dir))
            auto_names.append(label)

    if not irf_dicts:
        raise ValueError("irf_results must be non-empty")

    # Validate all dicts contain IrfResult objects
    for i, irf_dict in enumerate(irf_dicts):
        if not isinstance(irf_dict, dict):
            raise TypeError(
                f"irf_results element at index {i} must be a dict, got {type(irf_dict)}"
            )
        for shock_name, irf_result in irf_dict.items():
            if not isinstance(irf_result, IrfResult):
                raise TypeError(
                    f"irf_results[{i}]['{shock_name}'] must be an IrfResult, "
                    f"got {type(irf_result).__name__}"
                )

    # Set default plot_dir from Settings
    if plot_dir is None:
        settings = get_settings()
        plot_dir = settings.paths.plot_dir / "irfs"

    # Set default result names
    if result_names is None:
        result_names = auto_names
    elif len(result_names) != len(irf_dicts):
        raise ValueError(
            f"result_names length ({len(result_names)}) must match "
            f"irf_results length ({len(irf_dicts)})"
        )

    # Determine shocks to plot
    if shocks is None:
        # Use union of all shocks from all result dicts
        all_shocks: List[str] = []
        for irf_dict in irf_dicts:
            for shock_name in irf_dict.keys():
                if shock_name not in all_shocks:
                    all_shocks.append(shock_name)
        shocks = all_shocks

    if not shocks:
        raise ValueError("No shocks found in irf_results")
    if csv_filename is not None and len(shocks) != 1:
        raise ValueError("csv_filename can only be used when plotting a single shock.")

    # Extract var_titles from kwargs to use for shock labels
    var_titles = kwargs.get("var_titles", {}) or {}

    # Build shock_sizes dict
    if isinstance(shock_size, dict):
        shock_sizes = shock_size.copy()
    else:
        # If shock_size is a float, use it for all shocks
        shock_sizes = {shock_name: shock_size for shock_name in shocks}

    # Determine union of all variable names
    all_var_names: List[str] = []
    for irf_dict in irf_dicts:
        for irf_result in irf_dict.values():
            for name in irf_result.var_names:
                if name not in all_var_names:
                    all_var_names.append(name)
            for name in irf_result.y_names:
                if name not in all_var_names:
                    all_var_names.append(name)
            for name in irf_result.exog_names:
                if name not in all_var_names:
                    all_var_names.append(name)

    # Set default include_list
    if include_list is None:
        include_list = all_var_names

    # Filter to only variables in include_list
    full_list = [v for v in include_list if v in all_var_names]

    if not full_list:
        raise ValueError(
            f"None of the variables in include_list {list(include_list)} "
            f"are present in any result. Available variables: {all_var_names}"
        )

    # Plot each shock
    all_paths: List[Path] = []

    for shock_name in shocks:
        # Use var_titles to get a friendly name for the shock if available
        shock_label = var_titles.get(shock_name, shock_name)

        # Set default title for this shock
        shock_title = (
            title_str.format(shock=shock_label)
            if title_str and "{shock}" in title_str
            else (title_str if title_str else f"Impulse Response to {shock_label}")
        )
        if not show_title:
            shock_title = None

        # Set default prefix for this shock
        shock_prefix = prefix if prefix else f"irf_to_{shock_name}"

        # Get shock-specific size
        current_shock_size = shock_sizes.get(shock_name, 1.0)

        # Collect results for this shock across all result dicts
        shock_results = []
        result_labels = []

        for i, irf_dict in enumerate(irf_dicts):
            if shock_name in irf_dict:
                shock_results.append(irf_dict[shock_name])
                result_labels.append(result_names[i])

        if not shock_results:
            warnings.warn(
                f"Skipping shock '{shock_name}' because it is not present in any result.",
                stacklevel=2,
            )
            continue

        # Determine common time dimension
        n_periods_available = [r.UX.shape[0] for r in shock_results]
        min_periods = min(n_periods_available)

        if n_periods is not None:
            if n_periods > min_periods:
                raise ValueError(
                    f"Requested n_periods={n_periods} exceeds minimum available "
                    f"IRF horizon={min_periods} for shock '{shock_name}'"
                )
            actual_periods = n_periods
        else:
            actual_periods = min_periods

        # Build path_vals array: shape (n_results, actual_periods, n_vars)
        n_results = len(shock_results)
        n_vars = len(full_list)
        path_vals = np.full((n_results, actual_periods, n_vars), np.nan)

        for i, irf_result in enumerate(shock_results):
            for j, var_name in enumerate(full_list):
                if var_name in irf_result.var_names:
                    var_idx = irf_result.var_names.index(var_name)
                    path_vals[i, :, j] = (
                        current_shock_size * irf_result.UX[:actual_periods, var_idx]
                    )
                elif var_name in irf_result.y_names and irf_result.Y is not None:
                    var_idx = irf_result.y_names.index(var_name)
                    path_vals[i, :, j] = (
                        current_shock_size * irf_result.Y[:actual_periods, var_idx]
                    )
                elif var_name in irf_result.exog_names:
                    var_idx = irf_result.exog_names.index(var_name)
                    path_vals[i, :, j] = (
                        current_shock_size * irf_result.Z[:actual_periods, var_idx]
                    )

        # Call plot_paths for this shock
        paths = plot_paths(
            path_vals=path_vals,
            full_list=full_list,
            include_list=full_list,
            title_str=shock_title,
            x_str=x_str,
            prefix=shock_prefix,
            group_names=result_labels,
            plot_dir=plot_dir,
            plot_type=plot_type,
            save_csv=save_csv,
            csv_filename=csv_filename,
            **kwargs,
        )
        all_paths.extend(paths)

    return all_paths
