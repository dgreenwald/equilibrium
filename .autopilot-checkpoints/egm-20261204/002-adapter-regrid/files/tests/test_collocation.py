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
        model.optimality = lambda u, *args: u**3 - 2 * u + 2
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


@pytest.mark.parametrize("algorithm", ["newton", "hybrid", "time_iteration"])
def test_all_algorithms_agree(algorithm):
    from equilibrium.solvers.collocation import _solve_stages

    model = AnalyticModel()
    spec = explicit_spec(algorithm=algorithm)
    setup, c = _prepare_collocation(model, spec)
    r = _build_residuals(model, setup)
    result = _solve_stages(setup, r, c, spec)
    assert result.converged, result.failure_reason
    assert jnp.max(jnp.abs(r.batched(result.coefficients))) < spec.tolerance
    reference = _time_iteration(setup, r, c, spec)
    np.testing.assert_allclose(result.coefficients, reference.coefficients, atol=2e-8)


def test_flat_jacobian_order_and_finite_difference():
    import jax

    model = AnalyticModel(n_controls=2)
    spec = explicit_spec(approximation="tensor_chebyshev", tensor_points=2)
    setup, c = _prepare_collocation(model, spec)
    r = _build_residuals(model, setup)

    def flat(vector):
        return r.batched(vector.reshape(c.shape)).ravel()

    jacobian = jax.jacfwd(flat)(c.ravel())
    eye = np.eye(c.size) * 1e-5
    finite = np.stack(
        [(flat(c.ravel() + e) - flat(c.ravel() - e)) / 2e-5 for e in eye], axis=1
    )
    np.testing.assert_allclose(jacobian, finite, atol=1e-9)


@pytest.mark.parametrize("algorithm", ["newton", "hybrid"])
def test_newton_guard_before_tracing(algorithm):
    from equilibrium.solvers.collocation import _Residuals, _solve_stages

    model = AnalyticModel()
    spec = explicit_spec(algorithm=algorithm, max_newton_unknowns=1)
    setup, c = _prepare_collocation(model, spec)

    def forbidden(*args):
        raise AssertionError("must not trace")

    with pytest.raises(ValueError, match="29 unknowns.*time_iteration"):
        _solve_stages(setup, _Residuals(forbidden, forbidden, forbidden), c, spec)


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("singular", "singular_jacobian"),
        ("nonfinite", "nonfinite_residual"),
        ("line_search", "newton_line_search_failed"),
        ("limit", "newton_iteration_limit"),
    ],
)
def test_stacked_failures(mode, reason):
    from equilibrium.solvers.collocation import _stacked_newton

    model = AnalyticModel(beta=0)
    settings = {}
    if mode == "singular":
        model.optimality = lambda u, *args: jnp.ones_like(u)
    elif mode == "nonfinite":
        model.optimality = lambda u, *args: u * jnp.nan
    elif mode == "line_search":
        model.optimality = lambda u, *args: u**3 - 2 * u + 2
        settings = dict(max_backtracks=0)
    else:
        model.optimality = lambda u, *args: jnp.exp(u) - 2
        settings = dict(max_newton_iterations=1)
    spec = explicit_spec(algorithm="newton", **settings)
    setup, c = _prepare_collocation(model, spec)
    result = _stacked_newton(setup, _build_residuals(model, setup), c, spec)
    assert not result.converged
    assert result.failure_reason == reason
    assert jnp.all(jnp.isfinite(result.coefficients))
    if mode in ("nonfinite", "singular"):
        np.testing.assert_array_equal(result.coefficients, c)


@pytest.mark.parametrize("switch", ["cap", "tolerance", "converged"])
def test_hybrid_switch_rules(switch):
    from equilibrium.solvers.collocation import _solve_stages

    model = AnalyticModel(beta=0 if switch == "converged" else 0.2)
    settings = dict(hybrid_max_time_iterations=1 if switch == "cap" else 50)
    spec = explicit_spec(algorithm="hybrid", **settings)
    setup, c = _prepare_collocation(model, spec)
    result = _solve_stages(setup, _build_residuals(model, setup), c, spec)
    assert result.converged, result.failure_reason
    warm = [h for h in result.history if h.stage == "time_iteration"]
    newton = [h for h in result.history if h.stage == "newton"]
    if switch == "cap":
        assert len(warm) == 1 and newton[0].iteration == 1
    elif switch == "tolerance":
        assert warm[-1].coefficient_change <= spec.hybrid_switch_tolerance
        assert warm[-1].coefficient_change > spec.tolerance
        assert newton[0].iteration == 1
    else:
        assert not newton


def test_stacked_backtracking():
    from equilibrium.solvers.collocation import _stacked_newton

    model = AnalyticModel(beta=0)
    model.steady_components["u"][:] = 0.1
    model.optimality = lambda u, *args: u**2 - 1
    spec = explicit_spec(algorithm="newton")
    setup, c = _prepare_collocation(model, spec)
    result = _stacked_newton(setup, _build_residuals(model, setup), c, spec)
    assert result.converged
    assert result.history[0].step_size < 1


def test_hybrid_point_failure_is_terminal():
    from equilibrium.solvers.collocation import _solve_stages

    model = AnalyticModel()
    model.optimality = lambda u, *args: jnp.ones_like(u)
    spec = explicit_spec(algorithm="hybrid")
    setup, c = _prepare_collocation(model, spec)
    result = _solve_stages(setup, _build_residuals(model, setup), c, spec)
    assert result.failure_reason.startswith("pointwise_")
    assert all(h.stage == "time_iteration" for h in result.history)


def test_newton_strict_domain_and_converged_input():
    from equilibrium.solvers.collocation import _stacked_newton

    model = AnalyticModel(beta=0)
    model.transition = lambda u, x, z, p: x * 0 + 10 * u
    spec = explicit_spec(algorithm="newton", extrapolation="error", max_backtracks=0)
    setup, c = _prepare_collocation(model, spec)
    r = _build_residuals(model, setup)
    result = _stacked_newton(setup, r, c, spec)
    assert result.failure_reason == "next_state_outside_domain"
    np.testing.assert_array_equal(result.coefficients, c)
    from dataclasses import replace

    allowed = replace(spec, extrapolation="allow")
    first = _stacked_newton(setup, r, c, allowed)
    result = _stacked_newton(setup, r, first.coefficients, allowed)
    assert result.converged and not result.history


def test_public_exports_and_model_convenience():
    import equilibrium as eqm
    import equilibrium.solvers as solvers
    from equilibrium.solvers.collocation import solve_collocation

    for name in (
        "CollocationSpec",
        "CollocationIteration",
        "CollocationResult",
        "solve_collocation",
    ):
        assert getattr(eqm, name) is getattr(solvers, name)
    model = AnalyticModel()
    direct = solve_collocation(model, explicit_spec())
    convenience = eqm.Model.solve_nonlinear(model, explicit_spec())
    assert direct.converged and convenience.converged
    np.testing.assert_allclose(direct.coefficients, convenience.coefficients)
    assert direct.n_iterations == direct.time_iterations + direct.newton_iterations
    assert direct.model_label == model.label
    assert direct.state_names == ("x0", "z")
    assert direct.control_names == ("u0",)


@pytest.mark.parametrize("nx,names", [(0, ("z",)), (1, ()), (1, ("z",))])
def test_result_evaluation_and_defensive_copies(nx, names):
    from equilibrium.solvers.colloc_spec import CollocationSpec
    from equilibrium.solvers.collocation import solve_collocation

    model = AnalyticModel(n_x=nx, z_names=names)
    n = nx + len(names)
    spec = CollocationSpec(domain=([-1.0] * n, [1.0] * n), initialization="steady")
    result = solve_collocation(model, spec)
    assert result.converged
    state = np.zeros(n)
    expected = result.evaluate_states(state)
    assert expected.shape == (1,)
    np.testing.assert_allclose(result.evaluate(state[:nx], state[nx:]), expected)
    batch = np.tile(state, (3, 1))
    assert result.evaluate_states(batch).shape == (3, 1)
    np.testing.assert_allclose(
        result.evaluate(batch[:, :nx], batch[:, nx:]), np.tile(expected, (3, 1))
    )
    result.policy_function.coefficients = np.zeros_like(result.coefficients)
    np.testing.assert_allclose(result.evaluate_states(state), expected)
    for array in (
        result.coefficients,
        result.collocation_points,
        result.domain_lb,
        result.domain_ub,
    ):
        assert array.dtype == np.float64 and not array.flags.writeable
    with pytest.raises(ValueError, match="states must"):
        result.evaluate_states(np.zeros(n + 1))
    with pytest.raises(ValueError, match="finite"):
        result.evaluate_states(np.full(n, np.nan))
    with pytest.raises(ValueError, match="both be vectors"):
        result.evaluate(np.zeros((1, nx)), np.zeros(len(names)))
    with pytest.raises(ValueError, match="row counts"):
        result.evaluate(np.zeros((2, nx)), np.zeros((3, len(names))))


def test_result_construction_validates_layout():
    from dataclasses import replace

    from equilibrium.solvers.collocation import solve_collocation

    result = solve_collocation(AnalyticModel(), explicit_spec())
    with pytest.raises(ValueError, match="coefficients must"):
        replace(result, coefficients=result.coefficients[:, 0])
    with pytest.raises(ValueError, match="domain"):
        replace(result, domain_lb=np.array([-2.0, -2.0]))
    with pytest.raises(ValueError, match="collocation points"):
        replace(result, collocation_points=np.zeros((2, 2)))
    copied = replace(result)
    assert not np.shares_memory(copied.coefficients, result.coefficients)


def test_initial_residual_fast_path_and_nonfinite_failure():
    from equilibrium.solvers.collocation import solve_collocation

    model = AnalyticModel(beta=0)
    spec = explicit_spec()
    first = solve_collocation(model, spec)
    result = solve_collocation(model, spec, initial_coefficients=first.coefficients)
    assert result.converged and result.n_iterations == 0 and not result.history
    model.optimality = lambda u, *args: u * jnp.nan
    result = solve_collocation(model, spec, initial_coefficients=first.coefficients)
    assert (
        not result.converged and result.failure_reason == "nonfinite_initial_residual"
    )
    np.testing.assert_array_equal(result.coefficients, first.coefficients)


def test_bad_residual_shape():
    from equilibrium.solvers.collocation import solve_collocation

    model = AnalyticModel()
    model.optimality = lambda *args: jnp.zeros(2)
    with pytest.raises(ValueError, match="optimality residual must have shape"):
        solve_collocation(model, explicit_spec())


@pytest.fixture
def stochastic_growth():
    """Brock–Mirman calibration of the existing RBC equations, no data artifact."""
    from equilibrium import Model

    model = Model(label="collocation_growth")
    alpha, beta = 0.3, 0.95
    capital = (alpha * beta) ** (1 / (1 - alpha))
    model.params.update(alp=alpha, bet=beta, delta=1.0, gam=1.0, Z_bar=1.0)
    model.steady_guess.update(I=capital, log_K=np.log(capital))
    model.rules["intermediate"] += [
        ("K_new", "I + (1.0 - delta) * K"),
        ("K", "np.exp(log_K)"),
        ("Z", "Z_bar + Z_til"),
        ("fk", "alp * Z * (K ** (alp - 1.0))"),
        ("y", "Z * (K ** alp)"),
        ("c", "y - I"),
        ("uc", "c ** (-gam)"),
    ]
    model.rules["expectations"] += [
        ("E_Om_K", "bet * (uc_NEXT / uc) * (fk_NEXT + (1.0 - delta))")
    ]
    model.rules["transition"] += [("log_K", "np.log(K_new)")]
    model.rules["optimality"] += [("I", "E_Om_K - 1.0")]
    model.add_exog("Z_til", pers=0.8, vol=0.005)
    model.finalize()
    assert model.solve_steady(calibrate=False, display=False).success
    return model


@pytest.mark.parametrize("algorithm", ["time_iteration", "hybrid"])
def test_stochastic_growth_public_solve_and_local_derivatives(
    stochastic_growth, algorithm
):
    import jax

    from equilibrium import CollocationSpec

    model = stochastic_growth
    result = model.solve_nonlinear(
        CollocationSpec(algorithm=algorithm, max_levels=2, max_total_level=2)
    )
    assert result.converged, result.failure_reason
    assert result.final_residual <= result.spec.tolerance
    assert result.coefficients.shape == (result.collocation_points.shape[0], 1)
    assert result.coefficients.dtype == np.float64
    assert np.all(np.isfinite(result.coefficients))
    # Exact investment is alpha beta times output; polynomial approximates exp(log K).
    points = result.collocation_points
    exact = 0.3 * 0.95 * (1 + points[:, 1]) * np.exp(0.3 * points[:, 0])
    np.testing.assert_allclose(result.evaluate_states(points)[:, 0], exact, atol=2e-8)
    center = jnp.concatenate(
        (model.steady_components["x"], model.steady_components["z"])
    )
    derivative = jax.jacfwd(
        lambda s: evaluate_jax(result._approximation_data, result.coefficients, s)
    )(center)
    np.testing.assert_allclose(
        derivative,
        np.concatenate((model.linear_mod.G_x, model.linear_mod.G_z), axis=1),
        rtol=2e-4,
        atol=2e-6,
    )


def test_real_deterministic_analytic_model():
    from equilibrium import CollocationSpec, Model, solve_collocation

    model = Model(label="deterministic_quadratic_policy")
    model.rules["transition"] += [("x", ".5 * x")]
    model.rules["optimality"] += [("u", "u - 1.0 - x**2")]
    model.steady_guess.update(x=0.0, u=1.0)
    model.finalize()
    assert model.solve_steady(calibrate=False, display=False).success
    result = solve_collocation(
        model, CollocationSpec(domain=([-1.0], [1.0]), initialization="steady")
    )
    assert result.converged, result.failure_reason
    points = np.array([[-0.75], [0.0], [0.32]])
    np.testing.assert_allclose(
        result.evaluate(points, np.empty((3, 0))), 1 + points**2, atol=1e-10
    )


def test_nonfinite_newton_jacobian_preserves_policy():
    from equilibrium.solvers.collocation import _stacked_newton

    model = AnalyticModel()
    model.optimality = lambda u, *args: jnp.sqrt(u) - 1
    spec = explicit_spec(algorithm="newton")
    setup, c = _prepare_collocation(model, spec)
    result = _stacked_newton(setup, _build_residuals(model, setup), c, spec)
    assert result.failure_reason == "nonfinite_jacobian"
    np.testing.assert_array_equal(result.coefficients, c)


def test_time_iteration_rejects_nonfinite_full_residual():

    model = AnalyticModel(beta=0)
    spec = explicit_spec()
    setup, c = _prepare_collocation(model, spec)
    residuals = _build_residuals(model, setup)

    def nonfinite_after_update(coefficients):
        return jnp.full((len(setup.points), 1), jnp.nan)

    result = _time_iteration(
        setup, residuals._replace(batched=nonfinite_after_update), c, spec
    )
    assert result.failure_reason == "nonfinite_iterate"
    np.testing.assert_array_equal(result.coefficients, c)
