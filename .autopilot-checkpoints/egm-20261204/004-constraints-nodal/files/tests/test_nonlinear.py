"""Shared forward evaluation and finite intermediate acceptance regressions."""

import jax.numpy as jnp
import numpy as np
import pytest

from equilibrium.solvers.collocation import (
    _build_residuals,
    _prepare_collocation,
    solve_collocation,
)
from tests.test_collocation_residual import AnalyticModel, explicit_spec


@pytest.mark.parametrize("algorithm", ["time_iteration", "newton", "hybrid"])
@pytest.mark.parametrize("extrapolation", ["allow", "error"])
@pytest.mark.parametrize("initially_solved", [False, True])
def test_invalid_transition_never_converges(algorithm, extrapolation, initially_solved):
    model = AnalyticModel()
    model.transition = lambda u, x, z, p: jnp.full_like(x, jnp.nan)
    model.expectations = lambda *args: jnp.zeros(1)
    model.optimality = lambda u, x, z, E, p: u - (0 if initially_solved else 1)
    result = solve_collocation(
        model, explicit_spec(algorithm=algorithm, extrapolation=extrapolation)
    )
    assert not result.converged
    assert result.nonfinite_next_states > 0
    assert result.extrapolated_next_states == 0
    assert np.isfinite(result.max_extrapolation)


def test_off_grid_and_snapshots():
    model = AnalyticModel()
    model.steady_components["params"] = np.array([2.0])
    model.optimality = lambda u, x, z, E, p: u - p * (1 + x**2)
    result = solve_collocation(model, explicit_spec())
    points = np.array([[0.15, 0.23], [-0.37, 0.1]])
    assert np.max(np.abs(result.residuals_at(points))) < 1e-8
    model.steady_components["params"][:] = 99
    model.optimality = lambda *args: jnp.array([99.0])
    assert np.max(np.abs(result.residuals_at(points))) < 1e-8
    setup, c = _prepare_collocation(AnalyticModel(), explicit_spec())
    engine = _build_residuals(AnalyticModel(), setup)
    controls = jnp.array([[0.4], [0.8]])
    batch = engine.at_points(c, points, controls=controls)
    expected = jnp.stack([engine.point(u, s, c) for u, s in zip(controls, points)])
    np.testing.assert_allclose(batch, expected)
    assert engine.inspect_points(c, points)[3] == 0


@pytest.mark.parametrize("algorithm", ["time_iteration", "newton", "hybrid"])
def test_invalid_updated_policy_preserves_last_valid(algorithm):
    model = AnalyticModel()
    model.transition = lambda u, x, z, p: jnp.where(u > 0.5, jnp.nan, 0.2 * x)
    model.expectations = lambda *args: jnp.zeros(1)
    model.optimality = lambda u, x, z, E, p: u - 1
    result = solve_collocation(model, explicit_spec(algorithm=algorithm))
    assert not result.converged
    assert result.nonfinite_next_states == 0
    assert np.all(np.isfinite(result.coefficients))
    assert np.max(result.evaluate_states(result.collocation_points)) <= 0.5
