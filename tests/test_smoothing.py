"""Tests for smooth_shocks / SmoothedShocks and Model.with_active_shocks."""

import jax
import numpy as np
import pytest

from equilibrium import Model
from equilibrium.estimation import SmoothedShocks, smooth_shocks
from equilibrium.solvers import linear
from equilibrium.solvers.det_spec import DetSpec

jax.config.update("jax_enable_x64", True)

T = 12
OBS = {"I": "inv", "Z_til": "tfp"}


def _make_model():
    """RBC model with TFP and investment-efficiency shocks."""
    mod = Model(label="test_smoothing")
    mod.params.update({"alp": 0.6, "bet": 0.95, "delta": 0.1, "gam": 2.0, "Z_bar": 0.5})
    mod.steady_guess.update({"I": 0.5, "log_K": np.log(6.0)})
    mod.rules["intermediate"] += [
        ("K_new", "np.exp(psi_til) * I + (1.0 - delta) * K"),
        ("Z", "Z_bar + Z_til"),
        ("fk", "alp * Z * (K ** (alp - 1.0))"),
        ("y", "Z * (K ** alp)"),
        ("c", "y - I"),
        ("uc", "c ** (-gam)"),
        ("K", "np.exp(log_K)"),
    ]
    mod.rules["expectations"] += [
        (
            "E_Om_K",
            "bet * (uc_NEXT / uc) * (fk_NEXT + (1.0 - delta) * np.exp(-psi_til_NEXT))"
            " * np.exp(psi_til)",
        ),
    ]
    mod.rules["transition"] += [("log_K", "np.log(K_new)")]
    mod.rules["optimality"] += [("I", "E_Om_K - 1.0")]
    mod.add_exog("Z_til", pers=0.9, vol=0.01)
    mod.add_exog("psi_til", pers=0.8, vol=0.02)
    mod.finalize()
    mod.solve_steady(calibrate=False, display=False)
    mod.linearize()
    return mod


@pytest.fixture(scope="module")
def model():
    return _make_model()


@pytest.fixture(scope="module")
def truth(model):
    """True innovations and the linear path they generate from steady state."""
    rng = np.random.default_rng(0)
    eps = rng.normal(size=(T, 2)) * np.array([0.01, 0.02])
    spec = DetSpec.from_innovations(eps, list(model.exog_list))
    path = linear.solve_sequence_linear(
        spec, model, T + 1, calibrate_initial=False, save_results=False
    ).splice(T + 1)
    return eps, path


def _data(model, path):
    """Observables in deviations from steady state for data periods 1..T."""
    i_I = path.var_names.index("I")
    i_Z = path.exog_names.index("Z_til")
    inv = path.UX[1:, i_I] - path.UX[0, i_I]
    tfp = path.Z[1:, i_Z] - path.Z[0, i_Z]
    return np.column_stack([inv, tfp])


def test_recovers_true_innovations_and_path(model, truth):
    eps, path = truth
    res = smooth_shocks(model, _data(model, path), observables=OBS)

    assert res.initial == "steady_state"
    assert res.innovations.shape == (T, 2)
    assert res.result.UX.shape[0] == T + 1
    assert np.allclose(res.innovations, eps, atol=1e-8)
    assert np.allclose(res.result.UX, path.UX, atol=1e-8)
    assert np.allclose(res.result.Z, path.Z, atol=1e-8)
    assert np.isfinite(res.log_like)


def test_replay_reproduces_smoothed_path(model, truth):
    _, path = truth
    res = smooth_shocks(model, _data(model, path), observables=OBS)
    replay = linear.solve_sequence_linear(
        res.replay_spec(), model, T + 1, calibrate_initial=False, save_results=False
    ).splice(T + 1)
    assert np.allclose(replay.UX, res.result.UX, atol=1e-10)
    assert np.allclose(replay.Z, res.result.Z, atol=1e-10)


def test_unconditional_timing_and_replay(model, truth):
    _, path = truth
    res = smooth_shocks(
        model, _data(model, path), observables=OBS, initial="unconditional"
    )
    assert res.result.UX.shape[0] == T
    assert res.innovations.shape == (T - 1, 2)
    assert res.index == list(range(1, T))

    replay = linear.solve_sequence_linear(
        res.replay_spec(), model, T, calibrate_initial=False, save_results=False
    ).splice(T)
    assert np.allclose(replay.UX, res.result.UX, atol=1e-10)


def test_inactive_shocks_are_zero_and_model_unchanged(model, truth):
    _, path = truth
    vol_before = float(model.params["VOL_psi_til"])
    res = smooth_shocks(
        model,
        _data(model, path)[:, [1]],
        observables={"Z_til": "tfp"},
        active_shocks=["Z_til"],
    )
    i_psi = res.shock_names.index("psi_til")
    assert np.all(res.innovations[:, i_psi] == 0.0)
    assert res.active_shocks == ["Z_til"]
    assert float(model.params["VOL_psi_til"]) == vol_before


def test_dataframe_input_keeps_index(model, truth):
    pd = pytest.importorskip("pandas")
    _, path = truth
    dates = pd.period_range("2000Q1", periods=T, freq="Q").to_timestamp()
    df = pd.DataFrame(_data(model, path), index=dates, columns=["inv", "tfp"])
    res = smooth_shocks(model, df[["tfp", "inv"]], observables=OBS)
    assert res.index == list(dates)
    frame = res.to_frame()
    assert list(frame.columns) == list(model.exog_list)
    assert frame.index[0] == dates[0]


def test_save_load_round_trip(model, truth, tmp_path):
    pd = pytest.importorskip("pandas")
    _, path = truth
    dates = pd.period_range("2000Q1", periods=T, freq="Q").to_timestamp()
    df = pd.DataFrame(_data(model, path), index=dates, columns=["inv", "tfp"])
    res = smooth_shocks(model, df, observables=OBS, active_shocks=["Z_til", "psi_til"])
    res.save("fit", save_dir=tmp_path)

    loaded = SmoothedShocks.load(model.label, "fit", save_dir=tmp_path)
    assert np.allclose(loaded.innovations, res.innovations)
    assert np.allclose(loaded.result.UX, res.result.UX)
    assert np.allclose(loaded.result.Y, res.result.Y)
    assert loaded.shock_names == res.shock_names
    assert loaded.index[0] == dates[0].isoformat()
    assert loaded.observables == OBS
    assert loaded.initial == "steady_state"
    assert np.isclose(loaded.log_like, res.log_like)


def test_load_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="smooth_shocks"):
        SmoothedShocks.load("m", "nope", save_dir=tmp_path)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"initial": "diffuse"}, ValueError),
        ({"active_shocks": ["nope"]}, KeyError),
        ({"observables": {"I": "inv"}}, ValueError),  # array has 2 columns
    ],
)
def test_input_errors(model, truth, kwargs, error):
    _, path = truth
    args = {"observables": OBS, **kwargs}
    with pytest.raises(error):
        smooth_shocks(model, _data(model, path), **args)


def test_with_active_shocks(model):
    copy = model.with_active_shocks(["Z_til"])
    assert copy is not model
    assert float(copy.params["VOL_psi_til"]) == 0.0
    assert float(copy.params["VOL_Z_til"]) == float(model.params["VOL_Z_til"])
    assert float(model.params["VOL_psi_til"]) == 0.02
    assert copy._linearized and copy._calibrated is False
    with pytest.raises(KeyError):
        model.with_active_shocks(["nope"])
