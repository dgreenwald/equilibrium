"""Export statistics of plotted paths as LaTeX property lists."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Optional, Union

import numpy as np

from ..utils.io import latex_key, write_latex_property_list
from .preparation import PreparedPaths

STATS = ("min", "max", "abs_max", "first", "last")
PROP_NAME = "g_equilibrium_path_stats_prop"
COMMAND = "pathstat"


def _series_stats(values: np.ndarray, stats, periods) -> dict[str, float]:
    finite = np.isfinite(values)
    if not finite.any():
        return {}
    observed = values[finite]
    out = {}
    for stat in stats:
        if stat == "min":
            out["min"] = observed.min()
        elif stat == "max":
            out["max"] = observed.max()
        elif stat == "abs_max":
            out["abs_max"] = np.abs(observed).max()
        elif stat == "first":
            out["first"] = observed[0]
        elif stat == "last":
            out["last"] = observed[-1]
    for t in periods:
        if np.isfinite(values[t]):
            out[f"t{t}"] = values[t]
    return out


def path_stats(
    prep: PreparedPaths,
    key: str,
    *,
    stats: Sequence[str] = ("min", "max", "last"),
    periods: Sequence[int] = (),
    exclude_groups: Sequence[str] = (),
) -> dict[str, float]:
    """
    Statistics of prepared paths as ``{latex_key: value}``.

    Keys are ``<key>_<group>_<variable>_<stat>`` (each part through
    :func:`latex_key`), with ``t<n>`` as the stat for values at period ``n``.
    Statistics ignore missing values (NaN); series with no data are skipped.

    Parameters
    ----------
    prep : PreparedPaths
        Paths as plotted (``prepare_deterministic_paths``).
    key : str
        Namespace for this figure, e.g. ``"fig3"``.
    stats : sequence of str, default ("min", "max", "last")
        Any of ``"min"``, ``"max"``, ``"abs_max"``, ``"first"``, ``"last"``
        (first/last finite value).
    periods : sequence of int, optional
        Rows whose values to export (row 0 is the initial state; row 1 impact).
    exclude_groups : sequence of str, optional
        Result names to skip, e.g. the overlay.
    """
    unknown = sorted(set(stats) - set(STATS))
    if unknown:
        raise ValueError(f"Unknown stats {unknown}; choose from {STATS}")
    n_periods = prep.path_vals.shape[1]
    bad = [t for t in periods if not 0 <= t < n_periods]
    if bad:
        raise ValueError(f"periods {bad} outside the {n_periods} plotted rows")

    out: dict[str, float] = {}
    prefix = latex_key(key)
    for g, group in enumerate(prep.result_names):
        if group in exclude_groups:
            continue
        for v, var in enumerate(prep.var_names):
            series_stats = _series_stats(prep.path_vals[g, :, v], stats, periods)
            for stat, value in series_stats.items():
                name = f"{prefix}_{latex_key(group)}_{latex_key(var)}_{stat}"
                out[name] = float(value)
    return out


def save_path_stats_to_latex(
    prep: PreparedPaths,
    key: str,
    *,
    stats: Sequence[str] = ("min", "max", "last"),
    periods: Sequence[int] = (),
    exclude_groups: Sequence[str] = (),
    tex_dir: Optional[Union[str, Path]] = None,
    floatfmt: str = ".3f",
) -> Path:
    """
    Write :func:`path_stats` to ``<tex_dir>/<key>_stats.tex``.

    In LaTeX, ``\\input`` the file and use ``\\pathstat{<key>}``, e.g.
    ``\\pathstat{fig3_baseline_tfp_shock_log_y_max}``. All figures share one
    property list, so several files can be input in the same document.

    Parameters
    ----------
    tex_dir : path, optional
        Default: ``<settings plot_dir>/tex``.
    floatfmt : str, default ".3f"
        Format of the written values.

    See :func:`path_stats` for the other parameters.

    Returns
    -------
    Path
    """
    values = path_stats(
        prep, key, stats=stats, periods=periods, exclude_groups=exclude_groups
    )
    if not values:
        raise ValueError(f"No finite plotted values to export for {key!r}")
    if tex_dir is None:
        from ..settings import get_settings

        tex_dir = Path(get_settings().paths.plot_dir) / "tex"
    path = Path(tex_dir) / f"{latex_key(key)}_stats.tex"
    write_latex_property_list(
        data=values,
        path=path,
        prop_name=PROP_NAME,
        command_str=COMMAND,
        floatfmt=floatfmt,
    )
    return path
