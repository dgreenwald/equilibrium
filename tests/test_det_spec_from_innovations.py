"""Tests for ``DetSpec.from_innovations``."""

import numpy as np
import pytest

from equilibrium import DetSpec
from equilibrium.solvers import deterministic, linear

from .test_load_initial_guess_from_label import create_test_model

EPS = np.array(
    [
        [0.01, 0.0],
        [0.0, 0.0],
        [0.005, -0.002],
    ]
)
NAMES = ["Z_til", "other"]


# ---------------------------------------------------------------------------
# Spec structure
# ---------------------------------------------------------------------------


def test_unanticipated_one_regime_per_period_with_news():
    spec = DetSpec.from_innovations(EPS, NAMES, label="path")
    spec.validate()
    assert spec.label == "path"
    # Row 1 is empty and is skipped by default.
    assert spec.n_regimes == 2
    assert spec.time_list == [2]
    assert spec.shocks == [
        [("Z_til", 0, 0.01)],
        [("Z_til", 0, 0.005), ("other", 0, -0.002)],
    ]


def test_skip_empty_false_keeps_every_period():
    spec = DetSpec.from_innovations(EPS, NAMES, skip_empty=False)
    assert spec.n_regimes == 3
    assert spec.time_list == [1, 2]
    assert spec.shocks[1] == []


def test_anticipated_single_regime():
    spec = DetSpec.from_innovations(EPS, NAMES, anticipated=True)
    spec.validate()
    assert spec.n_regimes == 1
    assert spec.time_list == []
    assert spec.shocks[0] == [
        ("Z_til", 0, 0.01),
        ("Z_til", 2, 0.005),
        ("other", 2, -0.002),
    ]


def test_start_offset():
    spec = DetSpec.from_innovations(EPS, NAMES, start=4)
    spec.validate()
    assert spec.shocks[0] == []  # quiet regime before the path starts
    assert spec.time_list == [4, 6]

    news = DetSpec.from_innovations(EPS, NAMES, start=4, anticipated=True)
    assert [per for _, per, _ in news.shocks[0]] == [4, 6, 6]


def test_tol_drops_small_values():
    eps = np.array([[1e-14, 0.02]])
    spec = DetSpec.from_innovations(eps, NAMES, tol=1e-12)
    assert spec.shocks == [[("other", 0, 0.02)]]


def test_mapping_and_1d_inputs():
    spec = DetSpec.from_innovations({"Z_til": [0.01, 0.0, 0.005]})
    assert spec.shocks == [[("Z_til", 0, 0.01)], [("Z_til", 0, 0.005)]]

    one_d = DetSpec.from_innovations(np.array([0.01, 0.0, 0.005]), ["Z_til"])
    assert one_d.shocks == spec.shocks and one_d.time_list == spec.time_list


def test_dataframe_input():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(EPS, columns=NAMES, index=pd.date_range("2021", periods=3))
    spec = DetSpec.from_innovations(df)
    expected = DetSpec.from_innovations(EPS, NAMES)
    assert spec.shocks == expected.shocks and spec.time_list == expected.time_list


def test_preset_par_paths_create_regimes():
    eps = np.zeros((3, 1))
    spec = DetSpec.from_innovations(
        eps, ["Z_til"], preset_par_paths={"delta": [0.1, 0.1, 0.12]}
    )
    spec.validate()
    assert spec.n_regimes == 2
    assert spec.time_list == [2]
    assert spec.preset_par_list[0]["delta"] == 0.1
    assert spec.preset_par_list[1]["delta"] == 0.12


def test_kwargs_forwarded():
    spec = DetSpec.from_innovations(
        EPS, NAMES, Nt=40, preset_par_init={"delta": 0.1}, label="x"
    )
    assert spec.Nt == 40 and spec.label == "x"
    assert spec.preset_par_list[0]["delta"] == 0.1


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"innovations": EPS, "shock_names": None}, "shock_names is required"),
        ({"innovations": EPS, "shock_names": ["a"]}, "2 columns but 1"),
        ({"innovations": EPS, "shock_names": ["a", "a"]}, "Duplicate"),
        ({"innovations": EPS * np.nan, "shock_names": NAMES}, "non-finite"),
        ({"innovations": EPS, "shock_names": NAMES, "start": -1}, "non-negative"),
        (
            {
                "innovations": EPS,
                "shock_names": NAMES,
                "preset_par_paths": {"delta": [0.1]},
            },
            "length 1",
        ),
        (
            {
                "innovations": EPS,
                "shock_names": NAMES,
                "anticipated": True,
                "preset_par_paths": {"delta": [0.1, 0.1, 0.1]},
            },
            "anticipated",
        ),
        (
            {"innovations": {"a": [1.0, 2.0], "b": [1.0]}, "shock_names": None},
            "different lengths",
        ),
    ],
)
def test_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DetSpec.from_innovations(**kwargs)


# ---------------------------------------------------------------------------
# Solver results
# ---------------------------------------------------------------------------

PATH = np.array([[0.01], [0.0], [0.005], [-0.003]])
NT = 60


@pytest.fixture(scope="module")
def model():
    mod = create_test_model(label="from_innovations_model")
    mod.solve_steady(calibrate=False, display=False)
    mod.linearize()
    return mod


def _manual_spec(path):
    spec = DetSpec(label="manual")
    for t, val in enumerate(path[:, 0]):
        spec.add_regime(t, time_regime=t)
        if val != 0.0:
            spec.add_shock(t, "Z_til", 0, float(val))
    return spec


def _spliced(result, Nt=NT):
    return result.splice(Nt) if result.n_regimes > 1 else result.regimes[0]


@pytest.mark.parametrize("solver", ["linear", "deterministic"])
def test_matches_manual_regime_loop(model, solver):
    solve = (
        linear.solve_sequence_linear
        if solver == "linear"
        else deterministic.solve_sequence
    )
    manual = _spliced(solve(_manual_spec(PATH), model, NT, save_results=False))
    built = _spliced(
        solve(
            DetSpec.from_innovations(PATH, ["Z_til"], skip_empty=False),
            model,
            NT,
            save_results=False,
        )
    )
    np.testing.assert_allclose(built.UX, manual.UX, atol=1e-10)
    np.testing.assert_allclose(built.Z, manual.Z, atol=1e-12)


@pytest.mark.parametrize("solver", ["linear", "deterministic"])
def test_skip_empty_does_not_change_paths(model, solver):
    solve = (
        linear.solve_sequence_linear
        if solver == "linear"
        else deterministic.solve_sequence
    )
    full = _spliced(
        solve(
            DetSpec.from_innovations(PATH, ["Z_til"], skip_empty=False),
            model,
            NT,
            save_results=False,
        )
    )
    skipped = _spliced(
        solve(DetSpec.from_innovations(PATH, ["Z_til"]), model, NT, save_results=False)
    )
    # Linear paths are identical; nonlinear ones agree up to solver tolerance.
    atol = 1e-10 if solver == "linear" else 1e-6
    np.testing.assert_allclose(skipped.UX, full.UX, atol=atol)
    np.testing.assert_allclose(skipped.Z, full.Z, atol=1e-12)


def test_timing_and_anticipation(model):
    news_path = np.array([[0.0], [0.0], [0.01]])
    i_z = model.exog_list.index("Z_til")
    i_inv = model.var_lists["u"].index("I")

    def solve(**kwargs):
        spec = DetSpec.from_innovations(news_path, ["Z_til"], **kwargs)
        return _spliced(
            deterministic.solve_sequence(spec, model, NT, save_results=False)
        )

    surprise = solve()
    news = solve(anticipated=True)

    # Row 2 hits at index 3 in both cases.
    for res in (surprise, news):
        assert np.allclose(res.Z[:3, i_z], res.Z[0, i_z])
        assert not np.isclose(res.Z[3, i_z], res.Z[0, i_z])

    steady_inv = surprise.UX[0, i_inv]
    # A surprise moves nothing before it hits; news moves investment at once.
    assert np.allclose(surprise.UX[:3, i_inv], steady_inv)
    assert not np.isclose(news.UX[1, i_inv], steady_inv, atol=1e-6)


def test_linear_solver_warns_about_anticipated_shocks(model):
    news = DetSpec.from_innovations({"Z_til": [0.0, 0.0, 0.01]}, anticipated=True)
    with pytest.warns(UserWarning, match="does not model anticipated shocks"):
        linear.solve_sequence_linear(news, model, NT, save_results=False)


def test_linear_solver_quiet_for_unanticipated(model, recwarn):
    spec = DetSpec.from_innovations({"Z_til": [0.0, 0.0, 0.01]})
    linear.solve_sequence_linear(spec, model, NT, save_results=False)
    assert not [w for w in recwarn if "anticipated" in str(w.message)]
