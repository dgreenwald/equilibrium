"""Tests for ``drop_initial`` on IRFs (pre-shock row aligned with deterministic paths)."""

import jax
import numpy as np
import pytest

from equilibrium import IrfResult
from equilibrium.solvers import linear
from equilibrium.solvers.calibration import PointTarget, ShockParam, calibrate
from equilibrium.solvers.det_spec import DetSpec
from equilibrium.solvers.linear_spec import LinearSpec
from equilibrium.utils.io import load_model_irfs

from .test_calibration import create_simple_model

jax.config.update("jax_enable_x64", True)

NT = 30


@pytest.fixture(scope="module")
def model():
    return create_simple_model(label="test_irf_drop_initial")


def test_default_is_unchanged(model):
    irf = model.linear_mod.compute_irfs(NT)["Z_til"]
    assert not irf.has_initial
    assert irf.impact_index == 0
    assert irf.UX.shape[0] == NT
    assert np.allclose(irf.UX[0], model.linear_mod.irfs[0, 0, : irf.UX.shape[1]])


def test_keep_initial_prepends_zero_row(model):
    dropped = model.linear_mod.compute_irfs(NT)["Z_til"]
    kept = model.linear_mod.compute_irfs(NT, drop_initial=False)["Z_til"]

    assert kept.has_initial
    assert kept.impact_index == 1
    for name in ("UX", "Z", "Y"):
        arr_kept, arr_dropped = getattr(kept, name), getattr(dropped, name)
        assert arr_kept.shape[0] == NT + 1
        assert np.all(arr_kept[0] == 0.0)
        assert np.allclose(arr_kept[1:], arr_dropped)

    # Raw tensor always starts at impact.
    assert model.linear_mod.irfs.shape[1] == NT


def test_recompute_invalidates_cache(model):
    first = model.linear_mod.compute_irfs(NT, drop_initial=False)
    second = model.linear_mod.compute_irfs(NT + 5)
    assert first is not second
    assert second["Z_til"].UX.shape[0] == NT + 5


def test_kept_irf_aligns_with_linear_sequence(model):
    """Row t of the IRF matches row t of a period-0 shock path, up to scale."""
    irf = model.linear_mod.compute_irfs(NT, drop_initial=False)["Z_til"]

    spec = DetSpec()
    spec.add_shock(0, "Z_til", 0, 0.01)
    # Same steady state as the IRF: the model as solved (calibrate=False).
    path = linear.solve_sequence_linear(
        spec, model, NT + 1, calibrate_initial=False, save_results=False
    )
    path = path.splice(T_max=NT + 1)
    dev = path.UX - path.UX[0]

    assert np.allclose(dev[0], 0.0)
    i = irf.var_names.index("I")
    scale = dev[1, i] / irf.UX[1, i]
    assert np.allclose(dev, scale * irf.UX, atol=1e-10)


def test_save_load_round_trip(model, tmp_path):
    model.compute_linear_irfs(NT, drop_initial=False, save_irfs=False)
    (tmp_path / "irfs").mkdir()
    model.save_linear_irfs(tmp_path / "irfs" / f"{model.label}.npz")

    loaded = load_model_irfs(model.label, "Z_til", save_dir=tmp_path)
    assert loaded.has_initial
    assert loaded.UX.shape[0] == NT + 1

    irf = model.linear_mod.get_irf_dict()["Z_til"]
    path = irf.save(tmp_path / "single.npz")
    assert IrfResult.load(path).has_initial


def test_linear_irf_calibration_uses_shifted_time(model):
    """With drop_initial=False, time=t+1 targets what time=t targeted before."""
    ref = model.linear_mod.compute_irfs(NT)["Z_til"]
    i = ref.var_names.index("I")
    target_value = 0.01 * ref.UX[5, i]

    result = calibrate(
        model=model,
        targets=[PointTarget(variable="I", time=6, value=target_value)],
        calib_params=[ShockParam("Z_til", initial=0.005, bounds=(0.0001, 0.1))],
        solver="linear_irf",
        spec=LinearSpec(shock_name="Z_til", Nt=NT, drop_initial=False),
        tol=1e-8,
        calibrate_initial=False,
    )
    assert result.success
    assert np.isclose(result.parameters_array[0], 0.01, rtol=1e-4)
