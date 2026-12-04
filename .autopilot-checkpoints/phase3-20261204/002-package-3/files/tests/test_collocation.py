"""Algorithm and public integration tests for collocation."""

import jax.numpy as jnp
import numpy as np
import pytest

from equilibrium.approx import evaluate_jax
from equilibrium.solvers.collocation import (
    _build_point_solver,
    _build_residuals,
    _prepare_collocation,
    _time_iteration,
)
from tests.test_collocation_residual import AnalyticModel, explicit_spec


@pytest.mark.parametrize("controls", [1, 2])
@pytest.mark.parametrize("initialization", ["steady", "linear"])
def test_time_iteration_known_policy(controls, initialization):
    model = AnalyticModel(n_controls=controls)
    spec = explicit_spec()
    if initialization == "linear":
        from dataclasses import replace

        spec = replace(spec, initialization="linear")
    setup, c = _prepare_collocation(model, spec)
    residuals = _build_residuals(model, setup)
    result = _time_iteration(setup, residuals, c, spec)
    assert result.converged, result.failure_reason
    assert result.history[-1].residual_norm < spec.tolerance
    assert result.coefficient_change < spec.tolerance
    # Exact quadratic policy: a + b x² + d z².
    b, d = 1 / (1 - 0.2 * 0.25), 1 / (1 - 0.2 * 0.64)
    a = (1 + 0.2 * d * 0.01) / (1 - 0.2)
    expected = a + b * setup.points[:, :1] ** 2 + d * setup.points[:, 1:2] ** 2
    np.testing.assert_allclose(
        evaluate_jax(setup.approximation_data, result.coefficients, setup.points),
        jnp.tile(expected, (1, controls)),
        atol=2e-8,
    )
    assert result.coefficients.dtype == jnp.float64


def test_point_masks_and_independent_backtracking():
    model = AnalyticModel()
    model.optimality = lambda u, x, z, E, p: u**2 - (1 + x**2)
    setup, c = _prepare_collocation(model, explicit_spec())
    residuals = _build_residuals(model, setup)
    solver = _build_point_solver(residuals, setup, explicit_spec())
    initial = jnp.where(setup.points[:, :1] == 0, 1.0, 0.1)
    values, failed, _ = solver(initial, c)
    assert not jnp.any(failed)
    np.testing.assert_allclose(
        values, jnp.sqrt(1 + setup.points[:, :1] ** 2), atol=1e-10
    )
    np.testing.assert_array_equal(values[setup.points[:, 0] == 0], 1)


@pytest.mark.parametrize("mode", ["singular", "nonfinite", "line_search", "limit"])
def test_point_failure_preserves_coefficients(mode):
    model = AnalyticModel()
    settings = {}
    if mode == "singular":
        model.optimality = lambda u, *args: jnp.ones_like(u)
    elif mode == "nonfinite":
        model.optimality = lambda u, *args: u * jnp.nan
    elif mode == "line_search":
        model.optimality = lambda u, *args: jnp.exp(u) + 1
        settings = dict(max_inner_iterations=30, max_backtracks=0)
    else:
        model.optimality = lambda u, *args: jnp.exp(u) - 2
        settings = dict(max_inner_iterations=1)
    spec = explicit_spec(**settings)
    setup, c = _prepare_collocation(model, spec)
    result = _time_iteration(setup, _build_residuals(model, setup), c, spec)
    assert not result.converged
    assert result.history[-1].failed_nodes == setup.points.shape[0]
    assert result.failure_reason.startswith("pointwise_")
    np.testing.assert_array_equal(result.coefficients, c)


def test_damping_joint_convergence_and_limit():
    model = AnalyticModel(beta=0)
    spec = explicit_spec(damping=0.5, max_time_iterations=1)
    setup, c = _prepare_collocation(model, spec)
    result = _time_iteration(setup, _build_residuals(model, setup), c, spec)
    assert result.failure_reason == "time_iteration_limit"
    target = setup.basis_inverse @ (1 + jnp.sum(setup.points**2, axis=1, keepdims=True))
    np.testing.assert_allclose(result.coefficients, 0.5 * target, atol=1e-12)
    assert result.history[0].step_size == 0.5
    assert result.coefficient_change > spec.tolerance


def test_strict_extrapolation_preserves_previous():
    model = AnalyticModel(beta=0)
    model.transition = lambda u, x, z, p: x + 10 * u
    spec = explicit_spec(extrapolation="error")
    setup, c = _prepare_collocation(model, spec)
    result = _time_iteration(setup, _build_residuals(model, setup), c, spec)
    assert result.failure_reason == "next_state_outside_domain"
    np.testing.assert_array_equal(result.coefficients, c)
