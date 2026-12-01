"""Tests for PlotStyleSpec.from_style_table (partial style entries)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.axes  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from equilibrium.plot import (  # noqa: E402
    PlotStyleSpec,
    plot_deterministic_results,
    plot_irf_results,
)
from equilibrium.solvers.results import IrfResult  # noqa: E402

from .test_plot_overlays import _save_path_result  # noqa: E402


def test_partial_entries_fill_only_given_fields():
    spec = PlotStyleSpec.from_style_table(
        {
            "baseline": ("Baseline", "firebrick", "-", "o"),
            "labor": ("Labor", "cornflowerblue"),
            "skip_color": ("Alt", None, "--"),
            "baseline_shock": {"linestyle": ":"},
            "gam": "High Risk Aversion",
        },
        zero_line=True,
    )
    assert spec.group_titles == {
        "baseline": "Baseline",
        "labor": "Labor",
        "skip_color": "Alt",
        "gam": "High Risk Aversion",
    }
    assert spec.group_colors == {"baseline": "firebrick", "labor": "cornflowerblue"}
    assert spec.group_styles == {
        "baseline": "-",
        "skip_color": "--",
        "baseline_shock": ":",
    }
    assert spec.marker_styles == {"baseline": "o"}
    assert spec.zero_line is True
    assert spec.title_untitled_groups is True


@pytest.mark.parametrize(
    "table, error, match",
    [
        ({"a": ("t", "c", "-", "o", "extra")}, ValueError, "at most 4"),
        ({"a": {"colour": "red"}}, ValueError, "unknown fields"),
        ({"a": 3}, TypeError, "str, tuple or dict"),
    ],
)
def test_invalid_entries(table, error, match):
    with pytest.raises(error, match=match):
        PlotStyleSpec.from_style_table(table)


def test_style_dicts_cannot_be_passed_alongside_table():
    with pytest.raises(TypeError, match="style table"):
        PlotStyleSpec.from_style_table({}, group_colors={"a": "red"})


@pytest.fixture
def drawn(monkeypatch):
    """Record (label, color, linestyle, marker) of every line drawn."""
    lines = []
    original = matplotlib.axes.Axes.plot

    def spy(self, *args, **kwargs):
        if "linestyle" in kwargs:
            lines.append(
                (
                    kwargs.get("label"),
                    kwargs.get("color"),
                    kwargs.get("linestyle"),
                    kwargs.get("marker"),
                )
            )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", spy)
    return lines


def test_experiment_override_inherits_model_fields(tmp_path, drawn):
    _save_path_result(tmp_path, "baseline", "shock")
    _save_path_result(tmp_path, "alt", "shock", scale=2.0)
    spec = PlotStyleSpec.from_style_table(
        {
            "baseline": ("Baseline", "firebrick", "-", "o"),
            "baseline_shock": {"linestyle": ":"},
            # "alt" is not listed at all.
        }
    )
    plot_deterministic_results(
        result_labels=[("baseline", "shock"), ("alt", "shock")],
        result_kind="deterministic",
        include_list=["log_y"],
        save_dir=tmp_path,
        plot_dir=tmp_path / "plots",
        plot_spec=spec,
        save_csv=False,
    )
    assert ("Baseline", "firebrick", ":", "o") in drawn
    # Unlisted result: labeled with its name, default style.
    assert ("alt_shock", None, "-", None) in drawn


def test_untitled_groups_unchanged_for_plain_specs(tmp_path, drawn):
    _save_path_result(tmp_path, "baseline", "shock")
    _save_path_result(tmp_path, "alt", "shock", scale=2.0)
    plot_deterministic_results(
        result_labels=[("baseline", "shock"), ("alt", "shock")],
        result_kind="deterministic",
        include_list=["log_y"],
        save_dir=tmp_path,
        plot_dir=tmp_path / "plots",
        plot_spec=PlotStyleSpec(group_titles={"baseline": "Baseline"}),
        save_csv=False,
    )
    labels = {line[0] for line in drawn}
    assert "Baseline" in labels and "alt_shock" not in labels


def test_irf_plots_use_partial_table(tmp_path, drawn):
    def irf(scale):
        return {
            "eps": IrfResult(
                UX=scale * np.ones((5, 1)),
                Z=np.zeros((5, 1)),
                var_names=["y"],
                exog_names=["eps"],
                shock_name="eps",
            )
        }

    spec = PlotStyleSpec.from_style_table({"baseline": ("Baseline", "firebrick")})
    plot_irf_results(
        [irf(1.0), irf(2.0)],
        result_names=["baseline", "variant"],
        plot_dir=tmp_path,
        save_csv=False,
        **spec.to_kwargs(),
    )
    assert ("Baseline", "firebrick", "-", None) in drawn
    assert ("variant", None, "-", None) in drawn
