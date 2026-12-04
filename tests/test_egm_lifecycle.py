"""Backward induction uses fixed continuation policies and per-period parameters."""

import jax.numpy as jnp
import numpy as np
import pytest

from equilibrium import Model
from equilibrium.approx.nodal import NodalGrid
from equilibrium.solvers._policy import evaluate_policy_jax
from equilibrium.solvers.egm_lifecycle import solve_egm_backward
from equilibrium.solvers.egm_spec import (
    Complementarity,
    EGMAdapter,
    EGMBoundaryPoint,
    EGMConstraint,
    EGMPoint,
    EGMSpec,
)


def lifecycle_problem():
    model = Model(label="egm_lifecycle")
    model.params.update(beta=0.9, R=1.05, y=1.0)
    model.rules["derived_param"] += [("discount", "beta*R")]
    model.rules["transition"] += [("assets", "R*(assets+y-consumption)")]
    model.rules["expectations"] += [("Euler", "discount*consumption/consumption_NEXT")]
    model.rules["optimality"] += [("consumption", "Euler-1")]
    model.finalize()
    names = tuple(model.var_lists["params"])
    bi, ri, yi = [names.index(n) for n in ("beta", "R", "y")]

    def moment(un, a, z, zn, p):
        return p[bi] * p[ri] / un

    def invert(a, z, m, p):
        c = 1 / m
        return EGMPoint(c + a / p[ri] - p[yi], c, jnp.all(m > 0))

    adapter = EGMAdapter(moment, invert, 1, ("consumption",), ("assets",))

    def boundary(x, z, side, p):
        return EGMBoundaryPoint(x + p[yi], side < 0, jnp.array(True))

    def diagnostics(u, x, z, r, p):
        slack = p[ri] * (x + p[yi] - u)
        return Complementarity(
            slack, -r, jnp.empty(0), jnp.all(u > 0) & jnp.all(slack >= -1e-10)
        )

    return model, adapter, EGMConstraint(boundary, diagnostics)


def test_one_step_analytic_constraint_and_terminal_preserved():
    model, adapter, constraint = lifecycle_problem()
    grid = NodalGrid(np.linspace(0, 4, 101))
    x = grid.get_grid_points()[:, 0]
    terminal = (x + 2.0)[:, None]
    result = solve_egm_backward(
        model,
        adapter=adapter,
        constraint=constraint,
        approximation=grid,
        future_grid=np.linspace(0, 10, 501),
        parameters=[{"beta": 0.9, "R": 1.05, "y": 1.0}],
        terminal_coefficients=terminal,
        spec=EGMSpec(tolerance=1e-8),
    )
    assert result.converged, result.policies[0].failure_reason
    assert result.periods == (0,) and result.failure_period is None
    current = result.policies[0]
    expected = np.minimum(x + 1, (x + 1 + 2 / 1.05) / 1.9)
    np.testing.assert_allclose(
        current.evaluate_states(x[:, None])[:, 0], expected, atol=1e-12
    )
    assert current.n_iterations == 1 and current.final_residual < 1e-8
    assert current.history[0].policy_defect > 1e-2
    np.testing.assert_array_equal(result.terminal_policy.coefficients, terminal)
    terminal[:] = 999
    np.testing.assert_array_equal(result.terminal_policy.coefficients, (x + 2)[:, None])
    errors, binding, feasible = current.complementarity_at(x[:, None])
    assert binding.any() and (~binding).any() and feasible.all() and errors.max() < 1e-8


def test_time_varying_income_returns_and_snapshot_structure():
    model, adapter, _ = lifecycle_problem()
    grid = NodalGrid(np.linspace(0, 10, 51))
    x = grid.get_grid_points()[:, 0]
    periods = [{"beta": 0.9, "R": 1.04, "y": 0.8}, {"beta": 0.9, "R": 1.1, "y": 0.4}]
    terminal = (x + 0.2)[:, None]
    result = solve_egm_backward(
        model,
        adapter=adapter,
        approximation=grid,
        parameters=periods,
        future_grid=np.linspace(0, 20, 201),
        terminal_coefficients=terminal,
        spec=EGMSpec(tolerance=1e-9),
    )
    assert result.converged, [
        (r.failure_reason, r.final_residual) for r in result.policies
    ]
    assert result.periods == (0, 1)
    h1 = 0.4 + 0.2 / 1.1
    h0 = 0.8 + h1 / 1.04
    for r, expected in zip(
        result.policies, [(x + h0) / (1 + 0.9 + 0.9**2), (x + h1) / (1 + 0.9)]
    ):
        np.testing.assert_allclose(
            r.evaluate_states(x[:, None])[:, 0], expected, atol=1e-12
        )
        assert r.final_residual < 1e-9
        assert r.coefficients.dtype == np.float64 and r.coefficients.shape == (51, 1)
    assert not model._steady_solved
    # Fresh batch shape forces a new trace after source model mutation.
    periods[0]["R"] = 99
    model.params["R"] = 99
    model.inner_functions = object()
    model.var_lists["u"][:] = ["replaced"]
    points = np.array([[0.13], [0.47], [3.2]])
    for r in result.policies:
        assert np.max(np.abs(r.residuals_at(points))) < 1e-9
    np.testing.assert_allclose(
        evaluate_policy_jax(*result.terminal_policy, jnp.array([[0.7]])), [[0.9]]
    )


def test_backward_failure_stops_earlier_periods_and_empty_horizon():
    model, adapter, _ = lifecycle_problem()
    grid = NodalGrid(np.linspace(0, 4, 21))
    terminal = grid.get_grid_points() + 1
    kwargs = dict(
        model=model,
        adapter=adapter,
        approximation=grid,
        terminal_coefficients=terminal,
        future_grid=np.linspace(0, 0.01, 5),
    )
    result = solve_egm_backward(**kwargs, parameters=[{}, {}])
    assert (
        not result.converged and result.failure_period == 1 and result.periods == (1,)
    )
    assert "uncovered_targets" in result.policies[0].failure_reason
    empty = solve_egm_backward(**kwargs, parameters=[])
    assert empty.converged and empty.periods == () and empty.policies == ()
    for spec in [EGMSpec(damping=0.5), EGMSpec(initialization="steady")]:
        with pytest.raises(ValueError, match="backward"):
            solve_egm_backward(**kwargs, parameters=[{}], spec=spec)


def test_public_exports_and_model_entry_points_without_steady():
    import equilibrium as eqm
    import equilibrium.solvers as solvers
    from equilibrium.approx import NodalGrid as PublicGrid

    for name in (
        "EGMSpec",
        "EGMAdapter",
        "EGMPoint",
        "EGMConstraint",
        "EGMBoundaryPoint",
        "Complementarity",
        "EGMIteration",
        "EGMResult",
        "EGMLifecycleResult",
        "solve_egm",
        "solve_egm_backward",
        "MarkovProcess",
        "rouwenhorst",
        "PolicyData",
        "evaluate_policy_jax",
    ):
        assert getattr(eqm, name) is getattr(solvers, name)
    assert PublicGrid is NodalGrid
    model = Model(label="egm_explicit_parameters")
    model.params.update(scale=2.0)
    model.rules["derived_param"] += [("level", "scale*2")]
    model.rules["transition"] += [("x", ".5*x")]
    model.rules["optimality"] += [("u", "u-level-x")]
    model.finalize()
    index = model.var_lists["params"].index("scale")
    adapter = eqm.EGMAdapter(
        lambda un, a, z, zn, p: un,
        lambda a, z, m, p: eqm.EGMPoint(2 * a, 2 * p[index] + 2 * a, jnp.array(True)),
        1,
        ("u",),
        ("x",),
    )
    grid = PublicGrid(np.linspace(-1, 1, 11))
    initial = np.zeros((11, 1))
    result = model.solve_egm(
        adapter=adapter,
        approximation=grid,
        future_grid=[-0.5, 0.5],
        initial_coefficients=initial,
        parameters={"scale": 3.0},
    )
    assert isinstance(result, eqm.EGMResult) and result.converged
    assert not model._steady_solved
    np.testing.assert_allclose(result.evaluate_states([[0.25]]), [[6.25]], atol=1e-12)
    backward = model.solve_egm_backward(
        adapter=adapter,
        approximation=grid,
        future_grid=[-0.5, 0.5],
        terminal_coefficients=initial,
        parameters=[{"scale": 4.0}],
    )
    assert backward.converged
    np.testing.assert_allclose(
        backward.policies[0].evaluate_states([[0.25]]), [[8.25]], atol=1e-12
    )
    with pytest.raises(ValueError, match="finite vector"):
        model.solve_egm(
            adapter=adapter,
            approximation=grid,
            future_grid=[-0.5, 0.5],
            initial_coefficients=initial,
            parameters=[np.nan],
        )
