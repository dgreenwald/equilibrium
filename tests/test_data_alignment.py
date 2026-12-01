"""Tests for equilibrium.io.read_dated_csv / align_data."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from equilibrium import SeriesTransform, align_data, read_dated_csv  # noqa: E402

from .test_plot_overlays import _frame, _prepare  # noqa: E402
from .test_smoothing import OBS, model, truth  # noqa: E402, F401
from .test_smoothing import T as T_SMOOTH  # noqa: E402

# -- read_dated_csv ----------------------------------------------------------


def _write(tmp_path, text, name="data.csv"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_read_first_column_as_dates(tmp_path):
    path = _write(tmp_path, "date,a,b\n2000-01-01,1,2\n2000-04-01,3,4\n")
    df = read_dated_csv(path, required=["a"])
    assert isinstance(df.index, pd.DatetimeIndex)
    assert list(df.columns) == ["a", "b"]
    assert df.loc["2000-04-01", "b"] == 4


def test_read_named_date_column(tmp_path):
    path = _write(tmp_path, "a,DATE\n1,2000-01-01\n3,2000-04-01\n")
    df = read_dated_csv(path, date_col="DATE")
    assert df.index.name == "DATE"
    assert list(df.columns) == ["a"]
    with pytest.raises(KeyError, match="Date column 'when'"):
        read_dated_csv(path, date_col="when")


def test_read_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.csv"):
        read_dated_csv(tmp_path / "missing.csv")

    path = _write(tmp_path, "date,a\n2000-01-01,1\n")
    with pytest.raises(KeyError, match=r"\['b', 'c'\]"):
        read_dated_csv(path, required=["a", "b", "c"])

    dup = _write(tmp_path, "date,a\n2000-01-01,1\n2000-01-01,2\n", "dup.csv")
    with pytest.raises(ValueError, match="duplicate dates"):
        read_dated_csv(dup)


def test_read_unsorted(tmp_path):
    path = _write(tmp_path, "date,a\n2000-04-01,2\n2000-01-01,1\n")
    with pytest.raises(ValueError, match="sort=True"):
        read_dated_csv(path)
    df = read_dated_csv(path, sort=True)
    assert list(df["a"]) == [1, 2]


# -- align_data --------------------------------------------------------------


def _df():
    dates = pd.period_range("2000Q1", periods=6, freq="Q").to_timestamp()
    return pd.DataFrame(
        {"x": [1.0, 2.0, 4.0, 7.0, 11.0, 16.0], "y": np.arange(6.0) * 10},
        index=dates,
    )


def test_deviations_from_start():
    df = _df()
    out = align_data(df, "2000-07-01")
    expected = (df - df.loc["2000-07-01"]).loc["2000-07-01":]
    pd.testing.assert_frame_equal(out, expected)
    assert (out.iloc[0] == 0).all()


def test_base_before_start():
    df = _df()
    out = align_data(df, "2000-10-01", base="2000-01-01")
    expected = (df - df.loc["2000-01-01"]).loc["2000-10-01":]
    pd.testing.assert_frame_equal(out, expected)


def test_no_deviations():
    df = _df()
    out = align_data(df, "2000-07-01", deviations=False)
    pd.testing.assert_frame_equal(out, df.loc["2000-07-01":])
    with pytest.raises(ValueError, match="deviations=False"):
        align_data(df, "2000-07-01", base="2000-01-01", deviations=False)


def test_columns_mapping_renames_and_orders():
    out = align_data(_df(), "2000-01-01", columns={"log_b": "y", "log_a": "x"})
    assert list(out.columns) == ["log_b", "log_a"]
    assert out["log_a"].iloc[2] == 3.0

    out = align_data(_df(), "2000-01-01", columns=["y"])
    assert list(out.columns) == ["y"]

    with pytest.raises(KeyError, match=r"\['nope'\].*available"):
        align_data(_df(), "2000-01-01", columns={"a": "x", "b": "nope"})


def test_start_must_match_one_row():
    with pytest.raises(KeyError, match="start '1990-01-01' is not in the index"):
        align_data(_df(), "1990-01-01")
    with pytest.raises(ValueError, match="several rows"):
        align_data(_df(), "2000")
    with pytest.raises(KeyError, match="base"):
        align_data(_df(), "2000-01-01", base="1990-01-01")


def test_n_periods():
    out = align_data(_df(), "2000-04-01", n_periods=3)
    assert len(out) == 3
    assert out.index[-1] == pd.Timestamp("2000-10-01")
    with pytest.raises(ValueError, match="Need 9 periods .* found 5"):
        align_data(_df(), "2000-04-01", n_periods=9)


def test_nan_in_base_row():
    df = _df()
    df.loc["2000-01-01", "y"] = np.nan
    with pytest.raises(ValueError, match=r"missing values for \['y'\]"):
        align_data(df, "2000-01-01")
    # Not selected, so not a problem.
    align_data(df, "2000-01-01", columns=["x"])


def test_ffill():
    df = _df()
    df.loc["2000-10-01", "x"] = np.nan
    with pytest.warns(UserWarning, match="Forward-filled 1"):
        out = align_data(df, "2000-04-01", deviations=False, ffill=True)
    assert out.loc["2000-10-01", "x"] == 4.0

    df.loc["2000-04-01", "y"] = np.nan
    with pytest.raises(ValueError, match=r"\['y'\].*start of the window"):
        align_data(df, "2000-04-01", deviations=False, ffill=True)


# -- integration -------------------------------------------------------------


def test_aligned_overlay_matches_date_zero():
    transforms = {"log_*": SeriesTransform(diff=True)}
    via_date_zero = _prepare(
        overlay_data=_frame(),
        overlay_date_zero="2000-01-01",
        overlay_aliases={"log_y": "gdp"},
        series_transforms=transforms,
    )
    aligned = align_data(
        _frame(), "2000-01-01", columns={"log_y": "gdp", "log_c": "log_c"}
    )
    via_align = _prepare(
        overlay_data=aligned,
        series_transforms=transforms,
        overlay_series_transforms="no_diff",
    )
    np.testing.assert_allclose(via_align.path_vals[-1], via_date_zero.path_vals[-1])


def test_smoother_timing(model, truth):  # noqa: F811
    """Base = pre-sample date, start = next period recovers the true shocks."""
    from equilibrium.estimation import smooth_shocks

    eps, path = truth
    dates = pd.period_range("2019Q4", periods=T_SMOOTH + 1, freq="Q").to_timestamp()
    levels = pd.DataFrame(
        {
            "inv": path.UX[:, path.var_names.index("I")],
            "tfp": path.Z[:, path.exog_names.index("Z_til")],
        },
        index=dates,
    )
    obs = align_data(levels, dates[1], base=dates[0])
    res = smooth_shocks(model, obs, observables=OBS)
    assert res.index == list(dates[1:])
    np.testing.assert_allclose(res.innovations, eps, atol=1e-8)
