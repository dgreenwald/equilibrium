"""Exact categorical integration and audited stochastic household benchmark."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from equilibrium import Model
from equilibrium.approx.nodal import NodalGrid, evaluate_nodal
from equilibrium.solvers._nonlinear import pack_parameters
from equilibrium.solvers.egm import solve_egm
from equilibrium.solvers.egm_spec import (
    Complementarity,
    EGMAdapter,
    EGMBoundaryPoint,
    EGMConstraint,
    EGMPoint,
    EGMSpec,
)
from equilibrium.solvers.markov import MarkovProcess, markov_conditional, rouwenhorst


def test_nonsymmetric_conditional_and_categorical_evaluation():
    process = MarkovProcess(("income",), [[2.0], [-1.0]], [[0.9, 0.1], [0.4, 0.6]])
    values = jnp.array([1.0, 3.0])
    actual = jax.vmap(lambda z: markov_conditional(process.as_jax(), z)[1] @ values)(
        jnp.array(process.states)
    )
    np.testing.assert_allclose(actual, [1.2, 2.2])
    assert not np.allclose(actual, values @ np.asarray(process.transition))
    grid = NodalGrid([0.0, 1.0], categories=process.states)
    policy = jnp.array([[1.0], [3.0], [2.0], [4.0]])
    np.testing.assert_allclose(
        evaluate_nodal(grid.as_jax(), policy, jnp.array([[0.5, 2.0], [0.5, -1.0]])),
        [[1.5], [3.5]],
    )
    assert np.isnan(evaluate_nodal(grid.as_jax(), policy, jnp.array([0.5, 0.5]))).all()
    assert np.isnan(markov_conditional(process.as_jax(), jnp.array([0.5]))[1]).all()


@pytest.mark.parametrize(
    "matrix",
    [
        [[0.9, 0.2], [0.4, 0.6]],
        [[1.1, -0.1], [0.4, 0.6]],
        [[np.nan, 0], [0, 1]],
        [[1.0]],
    ],
)
def test_invalid_probabilities(matrix):
    with pytest.raises(ValueError):
        MarkovProcess(("income",), [[0.0], [1.0]], matrix)


def compiled_household(process):
    model = Model(label="egm_markov_household")
    model.params.update(beta=0.95, R=1.04, gamma=2.0)
    model.rules["derived_param"] += [("discount", "beta*R")]
    model.rules["intermediate"] += [("income", "np.exp(log_income)")]
    model.rules["transition"] += [("assets", "R*(assets+income-consumption)")]
    model.rules["expectations"] += [
        ("Euler", "discount*(consumption/consumption_NEXT)**gamma")
    ]
    model.rules["optimality"] += [("consumption", "Euler-1")]
    model.add_exog("log_income")
    model.finalize(process=process)
    names = tuple(model.var_lists["params"])
    bi, ri, gi = [names.index(n) for n in ("beta", "R", "gamma")]

    def moment(un, a, z, zn, p):
        return p[bi] * p[ri] * un ** (-p[gi])

    def invert(a, z, m, p):
        c = m ** (-1 / p[gi])
        return EGMPoint(c + a / p[ri] - jnp.exp(z), c, jnp.all(m > 0))

    adapter = EGMAdapter(
        moment, invert, 1, ("consumption",), ("assets",), ("log_income",)
    )

    def boundary(x, z, side, p):
        return EGMBoundaryPoint(x + jnp.exp(z), side < 0, jnp.array(True))

    def diagnostics(u, x, z, r, p):
        slack = p[ri] * (x + jnp.exp(z) - u)
        return Complementarity(
            slack, -r, jnp.empty(0), jnp.all(u > 0) & jnp.all(slack >= -1e-10)
        )

    return model, adapter, EGMConstraint(boundary, diagnostics)


def test_audited_eggo_stochastic_port_without_steady_state():
    # Eggo's Rouwenhorst helper returns log income but its smoke fixture
    # subtracts it as income levels. Use exp(log_income) explicitly here.
    process = rouwenhorst(0.9, 0.2, 5)
    model, adapter, constraint = compiled_household(process)
    assert not model._steady_solved
    assert model.linear_mod is None
    assert not any(n.startswith("PERS_") for n in model.params)
    grid = NodalGrid(np.linspace(0, 10, 101), categories=process.states)
    points = grid.get_grid_points()
    initial = (points[:, 0] + np.exp(points[:, 1]))[:, None]
    result = solve_egm(
        model,
        adapter=adapter,
        constraint=constraint,
        approximation=grid,
        initial_coefficients=initial,
        future_grid=np.linspace(0, 20, 2001),
        spec=EGMSpec(tolerance=2e-3),
    )
    assert result.converged, result.failure_reason
    assert result.final_residual <= result.spec.tolerance
    assert (
        result.coefficients.shape == (505, 1)
        and result.coefficients.dtype == np.float64
    )
    errors, binding, feasible = result.complementarity_at(points)
    assert feasible.all() and binding.any() and (~binding).any()
    assert errors.max() <= result.spec.tolerance
    assert np.all(result.evaluate_states(points) > 0)
    assert not np.allclose(
        result.evaluate_states(points)[0::5], result.evaluate_states(points)[4::5]
    )
    frozen = result.residuals_at(points)
    model.params["beta"] = 0.1
    np.testing.assert_array_equal(result.residuals_at(points), frozen)
    with pytest.raises(ValueError, match="linearization"):
        model.linearize()
    with pytest.raises(ValueError, match="exact process state order"):
        solve_egm(
            model,
            adapter=adapter,
            constraint=constraint,
            approximation=NodalGrid(grid.x, categories=process.states[::-1]),
            initial_coefficients=initial,
            future_grid=[0.0, 20.0],
        )
    with pytest.raises(ValueError, match="derived"):
        pack_parameters(model, {"discount": 0.2})
    assert "discount" not in model.var_lists["params"]


def test_rouwenhorst_moments_and_defensive_copy():
    process = rouwenhorst(0.8, 0.1, 5, mean=0.2)
    z = np.asarray(process.states)[:, 0]
    np.testing.assert_allclose(
        np.asarray(process.transition) @ z, 0.2 + 0.8 * (z - 0.2), atol=1e-12
    )
    assert not process.states.flags.writeable and not process.transition.flags.writeable
    with pytest.raises(ValueError):
        replace(process, states=np.zeros((5, 1)))
