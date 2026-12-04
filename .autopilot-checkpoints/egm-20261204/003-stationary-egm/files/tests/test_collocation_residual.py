"""Setup, economic timing, projection and autodiff contracts."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from equilibrium.approx import evaluate_jax, make_tensor_chebyshev
from equilibrium.solvers.colloc_spec import CollocationSpec
from equilibrium.solvers.collocation import _build_residuals, _prepare_collocation
from equilibrium.solvers.quadrature import ExogenousProcess, deterministic_quadrature
from tests.test_colloc_spec import _FakeModel


class AnalyticModel(_FakeModel):
    """Nonlinear policy u = 1 + x² + z² + beta E[u_next]."""

    label = "analytic"

    def __init__(self, n_controls=1, n_x=1, z_names=("z",), beta=0.2):
        super().__init__(n_controls=n_controls, n_x=n_x, z_names=z_names)
        self.beta = beta
        self.linear_mod.G_x = np.ones((n_controls, n_x)) * 0.3
        self.linear_mod.G_z = np.ones((n_controls, len(z_names))) * 0.7

    def transition(self, u, x, z, params):
        return 0.5 * x

    def expectations(self, u, x, z, un, xn, zn, params):
        return un

    def optimality(self, u, x, z, E, params):
        return u - (1 + jnp.sum(x**2) + jnp.sum(z**2) + self.beta * E)


def explicit_spec(**kwargs):
    return CollocationSpec(
        domain=([-1.0, -1.0], [1.0, 1.0]), initialization="steady", **kwargs
    )


@pytest.mark.parametrize("kind", ["smolyak_chebyshev", "tensor_chebyshev"])
@pytest.mark.parametrize("controls", [1, 2])
def test_projection_fit_jit_gradient(kind, controls):
    model = AnalyticModel(n_controls=controls)
    setup, _ = _prepare_collocation(model, explicit_spec(approximation=kind))
    values = (
        np.arange(setup.points.shape[0] * controls, dtype=float).reshape(-1, controls)
        / 100
    )
    setup.approximation.fit(values)

    def project(v):
        return setup.basis_inverse @ v

    coefficients = project(jnp.array(values))
    np.testing.assert_allclose(
        coefficients, setup.approximation.coefficients, atol=1e-12
    )
    np.testing.assert_allclose(jax.jit(project)(values), coefficients, atol=1e-12)
    np.testing.assert_allclose(
        evaluate_jax(setup.approximation_data, coefficients, setup.points),
        values,
        atol=1e-12,
    )
    derivative = jax.jacfwd(project)(jnp.array(values))
    np.testing.assert_allclose(derivative[:, 0, :, 0], setup.basis_inverse)
    assert coefficients.dtype == jnp.float64


@pytest.mark.parametrize("controls", [1, 2])
def test_residual_point_batch_jit_and_exact_integration(controls):
    model = AnalyticModel(n_controls=controls)
    setup, coefficients = _prepare_collocation(model, explicit_spec())
    # Next policy is z², so E[u_next] = (.8 z)² + .1².
    values = jnp.tile(setup.points[:, 1:2] ** 2, (1, controls))
    coefficients = setup.basis_inverse @ values
    eager = _build_residuals(model, setup, jit=False)
    compiled = _build_residuals(model, setup)
    expected = values - (
        1
        + jnp.sum(setup.points**2, axis=1, keepdims=True)
        + 0.2 * ((0.8 * setup.points[:, 1:2]) ** 2 + 0.01)
    )
    np.testing.assert_allclose(eager.batched(coefficients), expected, atol=1e-12)
    np.testing.assert_allclose(compiled.batched(coefficients), expected, atol=1e-12)
    u, state = values[2], setup.points[2]
    np.testing.assert_allclose(
        compiled.point(u, state, coefficients), expected[2], atol=1e-12
    )
    for arg in range(3):
        derivative = jax.jacfwd(compiled.point, argnums=arg)(u, state, coefficients)
        assert jnp.all(jnp.isfinite(derivative))
    assert compiled.batched(coefficients).shape == values.shape


@pytest.mark.parametrize("nx,names", [(0, ("z",)), (1, ())])
def test_empty_state_blocks(nx, names):
    model = AnalyticModel(n_x=nx, z_names=names)
    spec = CollocationSpec(domain=([-1.0], [1.0]), initialization="steady")
    setup, coefficients = _prepare_collocation(model, spec)
    residual = _build_residuals(model, setup).batched(coefficients)
    assert residual.shape == (setup.points.shape[0], 1)
    assert residual.dtype == jnp.float64
    if not names:
        assert setup.rule.nodes.shape == (1, 0)


def test_transition_current_z_and_full_gradient():
    model = AnalyticModel()
    model.transition = lambda u, x, z, p: x * 0.2 + u * 0.1 + z * 0.3
    model.expectations = lambda u, x, z, un, xn, zn, p: un + xn + zn**2
    setup, c = _prepare_collocation(model, explicit_spec())
    point = _build_residuals(model, setup).point
    state, u = jnp.array([0.4, 0.2]), jnp.array([0.3])
    actual = point(u, state, c)
    xn = 0.2 * 0.4 + 0.1 * 0.3 + 0.3 * 0.2
    np.testing.assert_allclose(
        actual,
        0.3 - (1 + 0.4**2 + 0.2**2 + 0.2 * (xn + (0.8 * 0.2) ** 2 + 0.01)),
        atol=1e-12,
    )
    np.testing.assert_allclose(jax.jacfwd(point)(u, state, c), [[0.98]], atol=1e-12)


def test_initialization_and_custom_bounds():
    model = AnalyticModel()
    approx = make_tensor_chebyshev(dimension=2, n_points=(3, 4), lb=[-2, -3], ub=[2, 3])
    setup, c = _prepare_collocation(model, CollocationSpec(), approximation=approx)
    np.testing.assert_allclose(
        evaluate_jax(setup.approximation_data, c, setup.points),
        setup.points @ np.array([[0.3], [0.7]]),
        atol=1e-12,
    )
    setup, c = _prepare_collocation(
        model,
        CollocationSpec(),
        approximation=approx,
        initial_coefficients=np.ones_like(c),
    )
    np.testing.assert_array_equal(c, 1)
    with pytest.raises(ValueError, match="conflicts"):
        _prepare_collocation(
            model, CollocationSpec(tensor_points=7), approximation=approx
        )
    with pytest.raises(ValueError, match="bounds"):
        _prepare_collocation(model, explicit_spec(), approximation=approx)


@pytest.mark.parametrize("coefficients", [np.zeros(3), np.full((5, 1), np.nan)])
def test_bad_coefficients(coefficients):
    with pytest.raises(ValueError, match="initial_coefficients"):
        _prepare_collocation(
            AnalyticModel(), explicit_spec(), initial_coefficients=coefficients
        )


def test_quadrature_and_diagnostics():
    model = AnalyticModel()
    with pytest.raises(ValueError, match="innovation dimension"):
        _prepare_collocation(
            model, explicit_spec(), quadrature_rule=deterministic_quadrature()
        )
    setup, c = _prepare_collocation(model, explicit_spec(quadrature_kind="smolyak"))
    assert setup.rule.nodes.shape[1] == 1
    process = ExogenousProcess(("z",), np.eye(1), np.array([[2.0]]))
    setup, c = _prepare_collocation(
        model, explicit_spec(quadrature_degree=1), process=process
    )
    max_v, count = _build_residuals(model, setup).diagnostics(c)
    assert max_v == 0 and count == 0
    setup, c = _prepare_collocation(
        model, explicit_spec(quadrature_degree=3), process=process
    )
    max_v, count = _build_residuals(model, setup).diagnostics(c)
    assert max_v > 1 and count > 0


def test_x64_required():
    with jax.experimental.enable_x64(False):
        with pytest.raises(ValueError, match="x64"):
            _prepare_collocation(AnalyticModel(), explicit_spec())


def test_empty_expectations():
    model = AnalyticModel()
    model.expectations = lambda *args: jnp.empty(0)
    model.optimality = lambda u, x, z, E, p: u - x**2
    setup, c = _prepare_collocation(model, explicit_spec())
    np.testing.assert_allclose(
        _build_residuals(model, setup).batched(c), -setup.points[:, :1] ** 2
    )


def test_point_derivatives_match_finite_differences():
    model = AnalyticModel()
    model.transition = lambda u, x, z, p: 0.3 * x + 0.1 * u + 0.2 * z
    model.expectations = lambda u, x, z, un, xn, zn, p: un * xn + zn**2
    setup, c = _prepare_collocation(model, explicit_spec())
    c = setup.basis_inverse @ (1 + setup.points[:, :1] ** 2 + setup.points[:, 1:2])
    point = _build_residuals(model, setup).point
    args = [jnp.array([0.4]), jnp.array([0.2, -0.1]), c]
    rng = np.random.default_rng(7)
    for index in range(3):
        direction = jnp.array(rng.normal(size=args[index].shape))
        plus, minus = list(args), list(args)
        plus[index] = plus[index] + 1e-5 * direction
        minus[index] = minus[index] - 1e-5 * direction
        finite = (point(*plus) - point(*minus)) / 2e-5

        def moved(value):
            changed = list(args)
            changed[index] = value
            return point(*changed)

        _, tangent = jax.jvp(moved, (args[index],), (direction,))
        np.testing.assert_allclose(tangent, finite, atol=1e-8)


def test_residual_setup_arrays_are_dynamic_and_params_are_frozen():
    model = AnalyticModel()
    params = np.array([1.0])
    model.steady_components["params"] = params
    model.optimality = lambda u, x, z, E, p: u - p
    setup, c = _prepare_collocation(model, explicit_spec())
    residuals = _build_residuals(model, setup)
    params[:] = 7.0
    np.testing.assert_array_equal(
        residuals.batched(c), -np.ones((len(setup.points), 1))
    )
    compiled = jax.jit(residuals.raw_batched)
    changed = residuals.data._replace(params=jnp.array([2.0]))
    np.testing.assert_array_equal(
        compiled(c, changed), -2 * np.ones((len(setup.points), 1))
    )
