"""
Read dated data files and align them with model paths.

Model-specific formulas (logs, ratios, unit conversions) stay in project code;
these helpers cover the generic steps around them: reading a date-indexed CSV
with sanity checks, selecting and renaming columns, taking deviations from a
base date, and cutting the window that lines up with a model path.

Timing
------
Deterministic paths, IRFs computed with ``drop_initial=False`` and smoothed
paths all store the pre-shock (initial) state in row 0, and the first shock
hits in row 1.

- **Overlays.** Pass ``start`` = the data date that matches path row 0. With
  ``deviations=True`` and the default ``base`` that row is zero. Plot with
  ``overlay_series_transforms="no_diff"``, and leave ``overlay_date_zero``
  unset.
- **``smooth_shocks(initial="steady_state")``.** The first data row is path
  row 1 (row 0 is the steady state), so pass ``base`` = the pre-sample date
  and ``start`` = the period after it.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

__all__ = ["align_data", "read_dated_csv"]


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "pandas is required for data helpers; install with "
            "`pip install equilibrium[dataframe]`"
        ) from exc
    return pd


def _locate_label(index, label, what: str, where: str = "index") -> int:
    """
    Return the position of ``label`` in ``index``, which must match exactly one row.

    Parameters
    ----------
    index : pandas.Index
        Index to search.
    label : hashable
        Index label (e.g. a date string for a ``DatetimeIndex``).
    what : str
        Argument name used in error messages.
    where : str, default "index"
        Name of the index used in error messages.

    Returns
    -------
    int
    """
    try:
        pos = index.get_loc(label)
    except KeyError:
        if len(index):
            span = f" ({index[0]} ... {index[-1]})"
        else:
            span = " (empty)"
        raise KeyError(f"{what} {label!r} is not in the {where}{span}") from None
    if not isinstance(pos, (int, np.integer)):
        raise ValueError(f"{what} {label!r} matches several rows; give an exact label")
    return int(pos)


def read_dated_csv(
    path: Union[str, Path],
    *,
    date_col: Optional[str] = None,
    required: Sequence[str] = (),
    sort: bool = False,
):
    """
    Read a CSV with one date column into a date-indexed ``DataFrame``.

    Parameters
    ----------
    path : str or Path
        CSV file.
    date_col : str, optional
        Name of the date column. Default: the first column.
    required : sequence of str, optional
        Columns that must be present.
    sort : bool, default False
        Sort rows by date. If False, unsorted dates raise ``ValueError``.

    Returns
    -------
    pandas.DataFrame
        Indexed by the parsed dates.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    KeyError
        If ``date_col`` or a ``required`` column is missing.
    ValueError
        If dates are duplicated, or unsorted while ``sort=False``.

    Examples
    --------
    >>> df = read_dated_csv("data/irf_data.csv", date_col="DATE",
    ...                     required=["gdp", "inv"])  # doctest: +SKIP
    """
    pd = _require_pandas()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    if df.shape[1] == 0:
        raise ValueError(f"{path} has no columns")
    if date_col is None:
        date_col = df.columns[0]
    elif date_col not in df.columns:
        raise KeyError(
            f"Date column {date_col!r} not found in {path}; "
            f"available: {list(df.columns)}"
        )
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(
            f"{path} is missing required columns {missing}; "
            f"available: {list(df.columns)}"
        )
    if df.index.has_duplicates:
        dups = list(df.index[df.index.duplicated()].unique()[:5])
        raise ValueError(f"{path} has duplicate dates, e.g. {dups}")
    if not df.index.is_monotonic_increasing:
        if not sort:
            raise ValueError(
                f"{path} dates are not in increasing order; pass sort=True to sort"
            )
        df = df.sort_index()
    return df


def align_data(
    df,
    start: Any,
    *,
    base: Any = None,
    deviations: bool = True,
    n_periods: Optional[int] = None,
    columns: Union[Mapping[str, str], Sequence[str], None] = None,
    ffill: bool = False,
):
    """
    Cut a date-indexed ``DataFrame`` to the window that lines up with a model path.

    Steps, in order: select (and rename) ``columns``; subtract the ``base``
    row from the full frame; keep rows from ``start``; keep ``n_periods``
    rows; forward-fill.

    Parameters
    ----------
    df : pandas.DataFrame
        Data indexed by date (or any unique index).
    start : index label
        Label of the first row returned. Must match exactly one row. For
        overlays this is the date matching path row 0 (the pre-shock state).
    base : index label, optional
        Row subtracted from every row when ``deviations=True``. Default:
        ``start``. It is taken from the full frame, so it may come before
        ``start``.
    deviations : bool, default True
        Return deviations from the ``base`` row. False returns values as they
        are.
    n_periods : int, optional
        Return exactly this many rows. Raises if fewer are available.
    columns : dict or list of str, optional
        ``{model_variable: data_column}`` (as in ``smooth_shocks``'
        ``observables`` and ``overlay_aliases``), or column names to keep.
        Columns are renamed to the model names, in the given order. Default:
        all columns.
    ffill : bool, default False
        Forward-fill missing values in the window, with a warning giving the
        count. Raises if missing values remain at the start of the window.

    Returns
    -------
    pandas.DataFrame
        The window, with the original index.

    Examples
    --------
    Overlay data in deviations from the date matching path row 0:

    >>> aligned = align_data(df, "2000-01-01",
    ...                      columns={"log_y": "log_gdp"})  # doctest: +SKIP
    >>> fig.render(..., overlay_data=aligned,
    ...            overlay_series_transforms="no_diff")  # doctest: +SKIP

    Observables for ``smooth_shocks(initial="steady_state")``, whose first
    data row is path row 1:

    >>> obs = align_data(df, "2020-04-01", base="2020-01-01")  # doctest: +SKIP
    >>> smooth_shocks(mod, obs, observables=["log_y"])  # doctest: +SKIP
    """
    if not hasattr(df, "columns"):
        raise TypeError("align_data expects a pandas DataFrame")

    if columns is not None:
        if isinstance(columns, Mapping):
            mapping = {str(k): v for k, v in columns.items()}
        elif isinstance(columns, str):
            mapping = {columns: columns}
        else:
            mapping = {str(c): c for c in columns}
        missing = [col for col in mapping.values() if col not in df.columns]
        if missing:
            raise KeyError(
                f"Data columns {missing} not found; available: {list(df.columns)}"
            )
        df = df.loc[:, list(mapping.values())]
        df.columns = list(mapping)

    start_pos = _locate_label(df.index, start, "start")

    if deviations:
        base_pos = start_pos if base is None else _locate_label(df.index, base, "base")
        base_row = df.iloc[base_pos]
        nan_cols = [str(c) for c in df.columns[base_row.isna().to_numpy()]]
        if nan_cols:
            raise ValueError(
                f"Base row {df.index[base_pos]!r} has missing values for {nan_cols}"
            )
        df = df - base_row
    elif base is not None:
        raise ValueError("base is set but deviations=False")

    out = df.iloc[start_pos:]
    if n_periods is not None:
        if n_periods < 1:
            raise ValueError(f"n_periods must be positive, got {n_periods}")
        if len(out) < n_periods:
            raise ValueError(
                f"Need {n_periods} periods from {start!r}, found {len(out)}"
            )
        out = out.iloc[:n_periods]

    out = out.copy()
    if ffill:
        n_missing = int(out.isna().to_numpy().sum())
        if n_missing:
            out = out.ffill()
            still = [str(c) for c in out.columns[out.isna().any().to_numpy()]]
            if still:
                raise ValueError(
                    f"Columns {still} have missing values at the start of the "
                    f"window ({start!r}); forward-fill cannot fill them"
                )
            warnings.warn(
                f"Forward-filled {n_missing} missing values from {start!r}.",
                stacklevel=2,
            )
    return out
