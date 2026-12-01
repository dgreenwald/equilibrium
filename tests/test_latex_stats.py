"""Tests for latex_key, path statistics export and FigureSpec.save_stats_tex."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from equilibrium import latex_key  # noqa: E402
from equilibrium.plot import (  # noqa: E402
    FigureSpec,
    PlotStyleSpec,
    PreparedPaths,
    path_stats,
    save_path_stats_to_latex,
)
from equilibrium.solvers.results import SeriesTransform  # noqa: E402

from .test_plot_overlays import _frame, _save_path_result  # noqa: E402


@pytest.mark.parametrize(
    "value, expected",
    [
        ("Baseline (no MTM)", "Baseline_no_MTM"),
        ("fig-3", "fig_3"),
        ("  __a__b__ ", "a_b"),
        ("%%%", "unnamed"),
        (3, "3"),
    ],
)
def test_latex_key(value, expected):
    assert latex_key(value) == expected


def _prep():
    vals = np.array(
        [
            [[0.0, 10.0], [2.0, 11.0], [-3.0, np.nan], [1.0, 12.0]],
            [[np.nan] * 2] * 4,
        ]
    )
    return PreparedPaths(
        path_vals=vals,
        var_names=["log_y", "r"],
        result_names=["baseline (a)", "Data"],
        processed_results=[],
        n_periods=4,
    )


def test_path_stats_values_and_keys():
    stats = path_stats(
        _prep(), "fig-1", stats=("min", "max", "abs_max", "first", "last"), periods=(1,)
    )
    assert stats["fig_1_baseline_a_log_y_min"] == -3.0
    assert stats["fig_1_baseline_a_log_y_max"] == 2.0
    assert stats["fig_1_baseline_a_log_y_abs_max"] == 3.0
    assert stats["fig_1_baseline_a_log_y_first"] == 0.0
    assert stats["fig_1_baseline_a_log_y_last"] == 1.0
    assert stats["fig_1_baseline_a_log_y_t1"] == 2.0
    # NaNs are ignored; an all-NaN series (the empty overlay) is skipped.
    assert stats["fig_1_baseline_a_r_last"] == 12.0
    assert not any("Data" in key for key in stats)


def test_path_stats_period_with_nan_is_omitted():
    stats = path_stats(_prep(), "f", stats=(), periods=(2,))
    assert "f_baseline_a_log_y_t2" in stats
    assert "f_baseline_a_r_t2" not in stats


def test_path_stats_errors_and_exclusion():
    with pytest.raises(ValueError, match="Unknown stats"):
        path_stats(_prep(), "f", stats=("median",))
    with pytest.raises(ValueError, match="outside"):
        path_stats(_prep(), "f", periods=(4,))
    assert path_stats(_prep(), "f", exclude_groups=["baseline (a)"]) == {}


def test_save_path_stats_to_latex(tmp_path):
    path = save_path_stats_to_latex(_prep(), "fig-1", tex_dir=tmp_path, floatfmt=".2f")
    assert path == tmp_path / "fig_1_stats.tex"
    text = path.read_text()
    assert "{fig_1_baseline_a_log_y_max} {2.00}" in text
    assert "\\pathstat" in text
    with pytest.raises(ValueError, match="No finite"):
        save_path_stats_to_latex(
            _prep(), "x", tex_dir=tmp_path, exclude_groups=["baseline (a)"]
        )


# -- FigureSpec: exported values equal the plotted values --------------------


def _csv_series(csv_path, group, variable):
    import pandas as pd

    df = pd.read_csv(csv_path)
    rows = df[(df["group"] == group) & (df["variable"] == variable)]
    return rows.sort_values("period")["value"].to_numpy()


@pytest.mark.parametrize("deviation", [False, True])
def test_figure_spec_stats_match_plotted_csv(tmp_path, deviation):
    _save_path_result(tmp_path, "baseline", "shock", scale=1.0)
    _save_path_result(tmp_path, "alt", "shock", scale=3.0)
    labels = [("baseline", "shock"), ("alt", "shock")]
    fig = FigureSpec(
        labels,
        solver="path",
        name="cmp",
        overlay=True,
        overlay_date_zero="2000-01-01",
        deviation_from=("baseline", "shock") if deviation else None,
        plot_kwargs={"plot_deviation_baseline": False} if deviation else {},
    )
    style = PlotStyleSpec(
        series_transforms={"log_y": SeriesTransform(diff=True, to_percent=True)}
    )
    args = dict(
        style=style,
        include_list=["log_y", "log_c"],
        T_max=5,
        overlay_data=_frame(),
        overlay_aliases={"log_y": "gdp"},
    )
    fig.render(plot_dir=tmp_path / "plots", save_dir=tmp_path, **args)
    csv_path = next((tmp_path / "plots" / "cmp").glob("*.csv"))

    prep = fig.prepare(save_dir=tmp_path, **args)
    path = fig.save_stats_tex(
        save_dir=tmp_path, tex_dir=tmp_path / "tex", periods=(1,), **args
    )
    stats = path_stats(prep, "cmp", periods=(1,))
    assert path.exists() and "cmp_alt_shock_log_y_max" in path.read_text()

    for g, group in enumerate(prep.result_names):
        for v, var in enumerate(prep.var_names):
            plotted = _csv_series(csv_path, group, var)
            assert np.allclose(
                prep.path_vals[g, : len(plotted), v], plotted, equal_nan=True
            )
            key = f"cmp_{latex_key(group)}_{var}_max"
            if np.isfinite(plotted).any():
                assert np.isclose(stats[key], np.nanmax(plotted))

    if deviation:
        assert all("baseline" not in name for name in prep.result_names)
        # alt is 3x baseline, so its deviation is 2x baseline's level path.
        assert np.isclose(stats["cmp_alt_shock_log_c_t1"], 2 * 2 * 1.0)


def test_figure_spec_stats_exclude_overlay_and_key(tmp_path):
    _save_path_result(tmp_path, "baseline", "shock")
    fig = FigureSpec([("baseline", "shock")], solver="path", overlay=True)
    with pytest.raises(ValueError, match="key"):
        fig.save_stats_tex(save_dir=tmp_path, overlay_data=_frame())
    path = fig.save_stats_tex(
        key="k",
        include_overlay=False,
        save_dir=tmp_path,
        tex_dir=tmp_path,
        include_list=["log_y", "log_c"],
        overlay_data=_frame(),
    )
    assert "Data" not in path.read_text()
