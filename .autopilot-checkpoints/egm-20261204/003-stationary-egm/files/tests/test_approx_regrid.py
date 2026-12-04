import jax
import jax.numpy as jnp
import numpy as np
import pytest

from equilibrium.approx.regrid import linear_regrid, validate_grid


@pytest.mark.parametrize("controls", [1, 3])
def test_affine_vector_jit(controls):
    x = jnp.array([-2.0, -0.3, 0.2, 4.0])
    t = jnp.linspace(-2, 4, 31)
    slopes = jnp.arange(1.0, controls + 1)
    values = 2 + x[:, None] * slopes
    eager = linear_regrid(x, values, t)
    compiled = jax.jit(linear_regrid)(x, values, t)
    np.testing.assert_allclose(eager.values, 2 + t[:, None] * slopes, atol=1e-12)
    np.testing.assert_allclose(compiled.values, eager.values, atol=1e-12)
    assert eager.values.shape == (31, controls)
    assert eager.values.dtype == jnp.float64
    assert eager.valid_grid and not jnp.any(eager.uncovered)


@pytest.mark.parametrize("grid", [[0, 0, 1], [0, 2, 1], [0, np.nan, 1], [0], [[0, 1]]])
def test_grid_validation(grid):
    with pytest.raises(ValueError):
        validate_grid(grid)
    if np.shape(grid) == (3,):
        result = jax.jit(linear_regrid)(
            jnp.array(grid), jnp.ones((3, 2)), jnp.array([0.5])
        )
        assert not result.valid_grid
        assert np.all(np.isnan(result.values))


def test_boundaries_are_explicit():
    x, u, t = (
        jnp.array([0.0, 1.0]),
        jnp.array([[1.0], [3.0]]),
        jnp.array([-1.0, 0.5, 2.0]),
    )
    result = linear_regrid(x, u, t)
    np.testing.assert_array_equal(result.uncovered, [True, False, True])
    assert np.isnan(result.values[0, 0]) and np.isnan(result.values[-1, 0])
    assert result.max_extrapolation == 1
    np.testing.assert_allclose(
        linear_regrid(x, u, t, boundary="linear").values[:, 0], [-1, 2, 5]
    )
    np.testing.assert_allclose(
        jax.jacfwd(lambda v: linear_regrid(x, v, t[1:2]).values)(u)[0, 0, :, 0],
        [0.5, 0.5],
    )
