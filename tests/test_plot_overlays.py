"""Overlay handling in plot_deterministic_results / prepare_deterministic_paths."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.axes  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from equilibrium.plot import plot_deterministic_results  # noqa: E402
from equilibrium.solvers.results import DeterministicResult  # noqa: E402

T = 6


def _result(scale=1.0, label="baseline"):
    t = np.arange(T, dtype=float)
    return DeterministicResult(
        UX=np.column_stack([scale * t, 2 * scale * t]),
        Z=np.zeros((T, 1)),
        var_names=["log_y", "log_c"],
        exog_names=["z"],
        model_label=label,
    )


@pytest.fixture
def legend_labels(monkeypatch):
    """Record the labels passed to every Axes.legend call."""
    recorded = []
    original = matplotlib.axes.Axes.legend

    def spy(self, *args, **kwargs):
        if len(args) >= 2:
            recorded.extend(args[1])
        elif "labels" in kwargs:
            recorded.extend(kwargs["labels"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "legend", spy)
    return recorded


def test_overlay_in_legend_with_project_titles(tmp_path, legend_labels):
    plot_deterministic_results(
        [_result()],
        result_names=["baseline"],
        include_list=["log_y"],
        plot_dir=tmp_path,
        overlay_data={"log_y": np.arange(T, dtype=float)},
        overlay_name="Data",
        group_titles={"baseline": "Baseline"},
        save_csv=False,
    )
    assert "Baseline" in legend_labels
    assert "Data" in legend_labels


def test_overlay_hidden_with_legend_exclude(tmp_path, legend_labels):
    plot_deterministic_results(
        [_result()],
        result_names=["baseline"],
        include_list=["log_y"],
        plot_dir=tmp_path,
        overlay_data={"log_y": np.arange(T, dtype=float)},
        group_titles={"baseline": "Baseline"},
        legend_exclude=["Data"],
        save_csv=False,
    )
    assert "Data" not in legend_labels


# -- prepare_deterministic_paths overlays ------------------------------------


def _frame():
    pd = pytest.importorskip("pandas")
    dates = pd.period_range("1999Q3", periods=T + 2, freq="Q").to_timestamp()
    return pd.DataFrame(
        {
            "gdp": 10.0 + np.arange(T + 2),
            "log_c": 20.0 + np.arange(T + 2),
            "other": np.zeros(T + 2),
        },
        index=dates,
    )


def _prepare(**kwargs):
    from equilibrium.plot import prepare_deterministic_paths

    return prepare_deterministic_paths(
        [_result()], include_list=["log_y", "log_c"], result_names=["m"], **kwargs
    )


def test_dataframe_overlay_date_zero_and_aliases():
    prep = _prepare(
        overlay_data=_frame(),
        overlay_date_zero="2000-01-01",
        overlay_aliases={"log_y": "gdp"},
    )
    i_y = prep.var_names.index("log_y")
    i_c = prep.var_names.index("log_c")
    data = prep.path_vals[-1]
    # 2000Q1 is the third row of the frame (1999Q3, 1999Q4, 2000Q1, ...).
    assert data[0, i_y] == 12.0
    assert data[0, i_c] == 22.0
    assert data[1, i_y] == 13.0


def test_dataframe_overlay_defaults_to_first_row():
    prep = _prepare(overlay_data=_frame(), overlay_aliases={"log_y": "gdp"})
    assert prep.path_vals[-1, 0, prep.var_names.index("log_y")] == 10.0


def test_date_zero_must_match_one_row():
    with pytest.raises(KeyError, match="not in the overlay index"):
        _prepare(overlay_data=_frame(), overlay_date_zero="1980-01-01")
    with pytest.raises(ValueError, match="several rows"):
        _prepare(overlay_data=_frame(), overlay_date_zero="2000")


def test_date_zero_needs_dataframe():
    with pytest.raises(ValueError, match="DataFrame"):
        _prepare(overlay_data={"log_y": np.zeros(T)}, overlay_date_zero="2000-01-01")


def test_aliases_on_dict_overlay_and_missing_alias_column():
    prep = _prepare(overlay_data={"gdp": np.ones(T)}, overlay_aliases={"log_y": "gdp"})
    assert np.all(prep.path_vals[-1, :, prep.var_names.index("log_y")] == 1.0)
    with pytest.raises(KeyError, match="overlay_aliases"):
        _prepare(overlay_data={"x": np.ones(T)}, overlay_aliases={"log_y": "gdp"})


def test_no_diff_overlay_transforms():
    from equilibrium.solvers.results import SeriesTransform

    data = {"log_y": np.full(T, 0.5)}
    transforms = {"log_y": SeriesTransform(diff=True, to_percent=True)}
    no_diff = _prepare(
        overlay_data=data,
        series_transforms=transforms,
        overlay_series_transforms="no_diff",
    )
    i_y = no_diff.var_names.index("log_y")
    assert np.allclose(no_diff.path_vals[-1, :, i_y], 50.0)  # scaled, not diffed
    assert np.allclose(no_diff.path_vals[0, :, i_y], 100.0 * np.arange(T))
    with pytest.raises(ValueError, match="no_diff"):
        _prepare(overlay_data=data, overlay_series_transforms="nodiff")


# -- FigureSpec ----------------------------------------------------------------


def _save_path_result(tmp_path, model_label, experiment_label, scale=1.0):
    from equilibrium.io.results import resolve_output_path

    path = resolve_output_path(
        None,
        result_type="paths",
        model_label=model_label,
        experiment_label=experiment_label,
        save_dir=tmp_path,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    _result(scale, model_label).save(path, overwrite=True)


def test_figure_spec_validation():
    from equilibrium.plot import FigureSpec

    with pytest.raises(ValueError, match="solver"):
        FigureSpec([("m", "e")], solver="sequence")
    with pytest.raises(ValueError, match="style_overrides"):
        FigureSpec([("m", "e")], style_overrides={"colors": {}})
    with pytest.raises(ValueError, match="overlay=False"):
        FigureSpec([("m", "e")], overlay_date_zero="2000-01-01")
    with pytest.raises(ValueError, match="deviation_from"):
        FigureSpec([("m", "e")], deviation_from=("x", "e"))
    assert FigureSpec([("m", "e")]).result_kind == "sequence"
    assert FigureSpec([("m", "e")], solver="path").result_kind == "deterministic"


def test_figure_spec_styled_merges_overrides():
    from equilibrium.plot import FigureSpec, PlotStyleSpec

    spec = PlotStyleSpec(group_styles={"a": "-", "b": "-"}, group_titles={"a": "A"})
    item = FigureSpec([("m", "e")], style_overrides={"group_styles": {"b": "--"}})
    styled = item.styled(spec)
    assert styled.group_styles == {"a": "-", "b": "--"}
    assert styled.group_titles == {"a": "A"}
    assert spec.group_styles == {"a": "-", "b": "-"}  # shared spec untouched


def test_figure_spec_render_with_dataframe_overlay(tmp_path, legend_labels):
    from equilibrium.plot import FigureSpec, PlotStyleSpec

    _save_path_result(tmp_path, "baseline", "shock")
    item = FigureSpec(
        [("baseline", "shock")],
        solver="path",
        name="with_data",
        overlay=True,
        overlay_date_zero="2000-01-01",
    )
    spec = PlotStyleSpec(group_titles={"baseline_shock": "Baseline"})
    paths = item.render(
        style=spec,
        include_list=["log_y", "log_c"],
        overlay_data=_frame(),
        overlay_aliases={"log_y": "gdp"},
        plot_dir=tmp_path / "plots",
        save_dir=tmp_path,
        save_csv=False,
    )
    assert paths and all(p.exists() for p in paths)
    assert paths[0].parent == tmp_path / "plots" / "with_data"
    assert {"Baseline", "Data"} <= set(legend_labels)


def test_figure_spec_overlay_requires_data(tmp_path):
    from equilibrium.plot import FigureSpec

    item = FigureSpec([("baseline", "shock")], solver="path", overlay=True)
    with pytest.raises(ValueError, match="overlay_data"):
        item.render(plot_dir=tmp_path)


def test_plot_spec_is_alias_of_plot_style_spec():
    from equilibrium.plot import PlotSpec, PlotStyleSpec

    assert PlotSpec is PlotStyleSpec
