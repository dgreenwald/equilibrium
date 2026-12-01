"""Sequence solvers must not mutate the caller's model when re-solving.

A model solved with ``calibrate=False`` and passed to a sequence solver with
``calibrate_initial=True`` (the default) needs its steady state re-solved in
calibrated mode. That re-solve must happen on a copy, must refresh the
linearization, and must give the same paths as a model calibrated up front.
"""

import jax
import numpy as np
import pytest

from equilibrium.solvers import deterministic, linear
from equilibrium.solvers.det_spec import DetSpec

from .test_calibration import create_simple_model

jax.config.update("jax_enable_x64", True)

NT = 30
SOLVERS = {
    "deterministic": deterministic.solve_sequence,
    "linear_sequence": linear.solve_sequence_linear,
}


def _spec():
    spec = DetSpec()
    spec.add_shock(0, "Z_til", 0, 0.01)
    return spec


def _uncalibrated_model():
    # create_simple_model solves with calibrate=False, then linearizes.
    return create_simple_model(label="test_model_resolve")


def _calibrated_model():
    mod = create_simple_model(label="test_model_resolve")
    mod.solve_steady(calibrate=True)
    mod.linearize()
    return mod


def _path(result):
    return result.splice(NT).UX if result.n_regimes > 1 else result.regimes[0].UX


@pytest.mark.parametrize("solver", SOLVERS)
def test_caller_model_is_not_mutated(solver):
    mod = _uncalibrated_model()
    params_before = dict(mod.params)
    steady_before = {k: np.array(v) for k, v in mod.steady_components.items()}
    A_before = np.array(mod.linear_mod.A)

    SOLVERS[solver](_spec(), mod, NT, save_results=False)

    assert mod._calibrated is False
    assert dict(mod.params) == params_before
    for key, value in steady_before.items():
        assert np.array_equal(mod.steady_components[key], value)
    assert np.array_equal(mod.linear_mod.A, A_before)


@pytest.mark.parametrize("solver", SOLVERS)
def test_uncalibrated_model_matches_calibrated(solver):
    """Re-solving gives the same path as calibrating up front."""
    from_uncalibrated = SOLVERS[solver](
        _spec(), _uncalibrated_model(), NT, save_results=False
    )
    from_calibrated = SOLVERS[solver](
        _spec(), _calibrated_model(), NT, save_results=False
    )
    assert np.allclose(_path(from_uncalibrated), _path(from_calibrated), atol=1e-10)


def test_calibrate_initial_false_uses_model_as_solved():
    mod = _uncalibrated_model()
    for solve in SOLVERS.values():
        result = solve(_spec(), mod, NT, calibrate_initial=False, save_results=False)
        assert result is not None
    assert mod._calibrated is False


def test_solve_steady_invalidates_linearization():
    mod = _uncalibrated_model()
    assert mod._linearized
    mod.solve_steady(calibrate=True)
    assert not mod._linearized
