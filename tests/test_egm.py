"""EGM inverse identities, growth convergence, and forward-reference accuracy."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from equilibrium.approx import make_tensor_chebyshev
from equilibrium.solvers.colloc_spec import CollocationSpec
from equilibrium.solvers.collocation import solve_collocation
from equilibrium.solvers.egm import solve_egm
from equilibrium.solvers.egm_spec import EGMAdapter, EGMPoint, EGMSpec
from equilibrium.solvers.quadrature import ExogenousProcess
from tests.test_collocation_residual import AnalyticModel


def growth_adapter():
    def moments(un, xn, z, zn, p):
        k = jnp.exp(xn[0])
        c = (1 + zn[0]) * k**0.3 - un[0]
        return jnp.array([0.95 * 0.3 * (1 + zn[0]) * k ** (-0.7) / c])

    def invert(a, z, m, p):
        investment = jnp.exp(a[0])
        c = 1 / m[0]
        x = jnp.log((c + investment) / (1 + z[0])) / 0.3
        return EGMPoint(
            jnp.array([x]), jnp.array([investment]), (m[0] > 0) & (z[0] > -1)
        )

    return EGMAdapter(moments, invert, 1, ("I",), ("log_K",), ("Z_til",))


def growth_solve(model, count=500, degree=5, volatility=0.005, **kwargs):
    approximation = make_tensor_chebyshev(
        dimension=2, lb=[-2.1, -0.03], ub=[-1.5, 0.03], n_points=(degree, 3)
    )
    process = ExogenousProcess(("Z_til",), np.array([[0.8]]), np.array([[volatility]]))
    return solve_egm(
        model,
        adapter=growth_adapter(),
        spec=EGMSpec(initialization="steady", tolerance=2e-5, **kwargs),
        approximation=approximation,
        future_grid=np.linspace(-2.4, -1.2, count),
        process=process,
    )


@pytest.mark.parametrize("volatility", [0.0, 0.005])
def test_growth_analytic_and_forward_reference(stochastic_growth, volatility):
    result = growth_solve(stochastic_growth, volatility=volatility)
    assert result.converged, result.failure_reason
    assert result.coefficients.dtype == np.float64
    assert result.coefficients.shape == (15, 1)
    assert result.history[-1].inverse_error < 1e-8
    assert result.history[-1].policy_defect <= result.spec.tolerance
    assert result.final_residual <= result.spec.tolerance
    rng = np.random.default_rng(42)
    points = rng.uniform([-2.1, -0.03], [-1.5, 0.03], (41, 2))
    exact = 0.3 * 0.95 * (1 + points[:, 1]) * np.exp(0.3 * points[:, 0])
    np.testing.assert_allclose(result.evaluate_states(points)[:, 0], exact, atol=3e-6)
    process = ExogenousProcess(("Z_til",), np.array([[0.8]]), np.array([[volatility]]))
    reference = solve_collocation(
        stochastic_growth,
        CollocationSpec(initialization="steady", algorithm="time_iteration"),
        approximation=result.policy_function,
        process=process,
    )
    assert reference.converged, reference.failure_reason
    np.testing.assert_allclose(
        result.evaluate_states(points), reference.evaluate_states(points), atol=3e-6
    )
    assert np.max(np.abs(result.residuals_at(points))) < 3e-5
    saved = result.evaluate_states(points).copy()
    result.policy_function.coefficients[:] = 999
    np.testing.assert_array_equal(result.evaluate_states(points), saved)
    stochastic_growth.steady_components["params"] = jnp.zeros_like(
        stochastic_growth.steady_components["params"]
    )
    assert np.max(np.abs(result.residuals_at(points))) < 3e-5


def test_growth_refinement(stochastic_growth):
    errors = []
    points = np.column_stack(
        (np.linspace(-2.09, -1.51, 41), np.linspace(-0.029, 0.029, 41))
    )
    for count, degree in [(30, 3), (300, 3), (300, 5)]:
        result = growth_solve(
            stochastic_growth, count=count, degree=degree, max_iterations=150
        )
        # A coarse interpolation may hit a residual floor; never label it converged.
        assert result.failure_reason in (None, "iteration_limit"), result.failure_reason
        exact = 0.285 * (1 + points[:, 1]) * np.exp(0.3 * points[:, 0])
        errors.append(np.max(np.abs(result.evaluate_states(points)[:, 0] - exact)))
    assert errors[1] < errors[0]
    assert errors[2] < errors[1]


def simple_problem(controls=2):
    model = AnalyticModel(n_controls=controls, z_names=())
    model.optimality = lambda u, x, z, E, p: u - jnp.arange(1.0, controls + 1) * (1 + x)
    adapter = EGMAdapter(
        lambda un, xn, z, zn, p: un,
        lambda a, z, m, p: EGMPoint(
            2 * a, jnp.arange(1.0, controls + 1) * (1 + 2 * a), jnp.array(True)
        ),
        controls,
        tuple(model.var_lists["u"]),
        ("x0",),
    )
    approximation = make_tensor_chebyshev(dimension=1, lb=[-1.0], ub=[1.0], n_points=4)
    return model, adapter, approximation


def test_deterministic_multiple_controls_moments_and_shapes():
    model, adapter, approximation = simple_problem()
    result = solve_egm(
        model,
        adapter=adapter,
        spec=EGMSpec(initialization="steady"),
        future_grid=np.linspace(-0.5, 0.5, 11),
        approximation=approximation,
    )
    assert result.converged, result.failure_reason
    assert (
        result.coefficients.shape == (4, 2) and result.coefficients.dtype == np.float64
    )
    x = np.array([[-0.25], [0.33]])
    np.testing.assert_allclose(
        result.evaluate(x, np.empty((2, 0))), (1 + x) * np.array([1, 2]), atol=1e-12
    )
    assert np.max(np.abs(result.residuals_at(x))) < 1e-12


@pytest.mark.parametrize(
    "kind", ["folded", "uncovered", "identity", "continuation", "exhaustion"]
)
def test_failures_preserve_policy(kind):
    model, adapter, approximation = simple_problem(1)
    future = np.linspace(-0.5, 0.5, 11)
    spec = EGMSpec(initialization="steady")
    expected = kind
    if kind == "folded":
        adapter = replace(
            adapter, invert=lambda a, z, m, p: EGMPoint(-a, 1 - a, jnp.array(True))
        )
        expected = "invalid_inverse_or_grid"
    elif kind == "uncovered":
        future = future * 0.1
        expected = "uncovered_targets"
    elif kind == "identity":
        adapter = replace(
            adapter,
            invert=lambda a, z, m, p: EGMPoint(2 * a, 2 + 2 * a, jnp.array(True)),
        )
        expected = "inverse_identity_failed"
    elif kind == "continuation":
        future = future * 3
        spec = replace(spec, continuation_extrapolation="error")
        expected = "continuation_outside_domain"
    else:
        spec = replace(spec, damping=1e-10, max_iterations=1)
        expected = "iteration_limit"
    result = solve_egm(
        model,
        adapter=adapter,
        spec=spec,
        future_grid=future,
        approximation=approximation,
    )
    assert not result.converged
    assert result.failure_reason.startswith(expected), result.failure_reason
    if kind != "exhaustion":
        np.testing.assert_array_equal(result.coefficients, np.zeros((4, 1)))
    else:
        assert result.history[-1].policy_defect > spec.tolerance


def test_invalid_probe_names_and_initializer():
    model, adapter, approximation = simple_problem(1)
    kwargs = dict(
        model=model,
        adapter=adapter,
        approximation=approximation,
        future_grid=[-0.5, 0.5],
    )
    with pytest.raises(ValueError, match="initial_coefficients"):
        solve_egm(**kwargs)
    with pytest.raises(ValueError, match="names"):
        solve_egm(**{**kwargs, "adapter": replace(adapter, x_names=("wrong",))})
    with pytest.raises(ValueError, match="invalid"):
        solve_egm(
            **{
                **kwargs,
                "adapter": replace(
                    adapter, moments_integrand=lambda *args: jnp.array([jnp.nan])
                ),
            },
            spec=EGMSpec(initialization="steady"),
        )


def test_runtime_invalid_moments_and_eager_parity():
    import jax

    model, adapter, approximation = simple_problem(1)
    spec = EGMSpec(initialization="steady")
    kwargs = dict(
        model=model,
        adapter=adapter,
        spec=spec,
        approximation=approximation,
        future_grid=np.linspace(-0.5, 0.5, 11),
    )
    compiled = solve_egm(**kwargs)
    with jax.disable_jit():
        eager = solve_egm(**kwargs)
    np.testing.assert_allclose(compiled.coefficients, eager.coefficients, atol=1e-12)
    invalid = replace(
        adapter,
        moments_integrand=lambda un, a, z, zn, p: jnp.where(a > 0.1, jnp.nan, un),
        invert=lambda a, z, m, p: EGMPoint(2 * a, 1 + 2 * a, jnp.all(jnp.isfinite(m))),
    )
    result = solve_egm(**{**kwargs, "adapter": invalid})
    assert not result.converged
    assert "invalid_inverse_or_grid" in result.failure_reason
    assert result.history[-1].invalid_points > 0
    np.testing.assert_array_equal(result.coefficients, 0)


def test_inverse_probe_uses_integrated_moments():
    # A valid expected statistic need not be admissible at each shock node.
    model = AnalyticModel()
    model.optimality = lambda u, x, z, E, p: u - 1 - x
    adapter = EGMAdapter(
        lambda un, a, z, zn, p: 2 - zn**2,
        lambda a, z, m, p: EGMPoint(2 * a, 1 + 2 * a, jnp.all(m > 0)),
        1,
        ("u0",),
        ("x0",),
        ("z",),
    )
    process = ExogenousProcess(("z",), np.zeros((1, 1)), np.ones((1, 1)))
    approximation = make_tensor_chebyshev(
        dimension=2, lb=[-1, -0.1], ub=[1, 0.1], n_points=(3, 2)
    )
    result = solve_egm(
        model,
        adapter=adapter,
        approximation=approximation,
        process=process,
        future_grid=np.linspace(-0.5, 0.5, 11),
        spec=EGMSpec(initialization="steady"),
    )
    assert result.converged, result.failure_reason
