"""Borrowing-constrained consumption with explicit boundary and KKT orientation."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from equilibrium.approx.nodal import NodalGrid, evaluate_nodal
from equilibrium.solvers.egm import solve_egm
from equilibrium.solvers.egm_spec import (
    Complementarity,
    EGMAdapter,
    EGMBoundaryPoint,
    EGMConstraint,
    EGMPoint,
    EGMSpec,
)
from tests.test_collocation_residual import AnalyticModel


def household_problem():
    model = AnalyticModel(z_names=())
    model.steady_components["u"] = np.ones(1)
    beta, interest, income = 0.9, 1.05, 1.0
    model.transition = lambda u, x, z, p: interest * (x + income - u)
    model.expectations = lambda u, x, z, un, xn, zn, p: beta * interest * u / un
    model.optimality = lambda u, x, z, E, p: E - 1
    adapter = EGMAdapter(
        lambda un, a, z, zn, p: beta * interest / un,
        lambda a, z, m, p: EGMPoint(
            1 / m + a / interest - income, 1 / m, jnp.all(m > 0)
        ),
        1,
        ("u0",),
        ("x0",),
    )

    def boundary(x, z, side, p):
        return EGMBoundaryPoint(x + income, side < 0, jnp.array(True))

    def diagnostics(u, x, z, r, p):
        return Complementarity(
            model.transition(u, x, z, p),
            -r,
            jnp.empty(0),
            jnp.all(u > 0) & jnp.all(model.transition(u, x, z, p) >= -1e-10),
        )

    constraint = EGMConstraint(boundary, diagnostics)
    return model, adapter, constraint


def test_nodal_multilinear_shapes_and_no_clamping():
    grid = NodalGrid([0.0, 0.3, 1.0], ([-1.0, 1.0],))
    data = grid.as_jax()
    points = grid.get_grid_points()
    values = jnp.array(
        np.column_stack((1 + points[:, 0] + 2 * points[:, 1], 3 - points[:, 0]))
    )
    states = jnp.array([[-0.1, 0.2], [0.4, -0.5], [1.2, 0.1]])
    expected = jnp.stack(
        (1 + states[:, 0] + 2 * states[:, 1], 3 - states[:, 0]), axis=1
    )
    np.testing.assert_allclose(
        evaluate_nodal(data, values, states), expected, atol=1e-12
    )
    np.testing.assert_allclose(
        jax.jit(evaluate_nodal)(data, values, states), expected, atol=1e-12
    )
    assert evaluate_nodal(data, values, states[0]).shape == (2,)
    assert evaluate_nodal(data, values, states).dtype == jnp.float64
    assert np.isfinite(
        jax.jacfwd(lambda s: evaluate_nodal(data, values, s))(states[1])
    ).all()


def solve_household(**kwargs):
    model, adapter, constraint = household_problem()
    grid = NodalGrid(np.linspace(0, 4, 101))
    return solve_egm(
        model,
        adapter=adapter,
        constraint=constraint,
        approximation=grid,
        future_grid=np.linspace(0, 8, 2001),
        spec=EGMSpec(initialization="steady", tolerance=3e-4, **kwargs),
    )


def test_binding_interior_feasibility_and_independent_forward_reference():
    result = solve_household()
    assert result.converged, result.failure_reason
    assert result.final_residual < result.spec.tolerance
    errors, binding, feasible = result.complementarity_at(result.target_points)
    assert binding.any() and (~binding).any() and feasible.all()
    assert np.max(errors) <= result.spec.tolerance
    x = result.target_points[:, 0]
    c = result.evaluate_states(result.target_points)[:, 0]
    np.testing.assert_allclose(c[binding], x[binding] + 1, atol=1e-9)
    assert np.all(c > 0) and np.min(1.05 * (x + 1 - c)) >= -1e-10
    assert np.max(np.abs(result.residuals_at(result.target_points)[~binding])) < 4e-4
    # Equality residual is deliberately nonzero at the borrowing bound.
    assert result.residuals_at([[0.0]])[0, 0] < -0.01
    # Independent scalar bracketing, using the identical nodal representation.
    ref = np.ones_like(x)
    for _ in range(500):

        def point(a):
            def euler(consumption):
                an = 1.05 * (a + 1 - consumption)
                index = np.clip(np.searchsorted(x, an) - 1, 0, len(x) - 2)
                cn = ref[index] + (an - x[index]) / (x[index + 1] - x[index]) * (
                    ref[index + 1] - ref[index]
                )
                return 1 / consumption - 0.9 * 1.05 / cn

            return a + 1 if euler(a + 1) >= 0 else brentq(euler, 1e-9, a + 1)

        new = np.array([point(a) for a in x])
        if np.max(np.abs(new - ref)) < 1e-10:
            ref = new
            break
        ref = new
    np.testing.assert_allclose(c, ref, atol=2e-3)


def test_no_implicit_boundary_and_infeasible_callback_rejected():
    model, adapter, constraint = household_problem()
    grid = NodalGrid(np.linspace(0, 4, 31))
    kwargs = dict(
        model=model,
        adapter=adapter,
        approximation=grid,
        future_grid=np.linspace(0, 8, 301),
        spec=EGMSpec(initialization="steady"),
    )
    without = solve_egm(**kwargs)
    assert not without.converged and "uncovered_targets" in without.failure_reason
    bad = replace(
        constraint,
        boundary=lambda x, z, side, p: EGMBoundaryPoint(
            x + 2, side < 0, jnp.array(True)
        ),
    )
    failed = solve_egm(**kwargs, constraint=bad)
    assert not failed.converged and "infeasible_constraint" in failed.failure_reason
    np.testing.assert_allclose(failed.evaluate_states([[0.0]]), 1.0)
