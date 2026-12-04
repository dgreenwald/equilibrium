from dataclasses import replace

import jax.numpy as jnp
import pytest

from equilibrium.solvers.egm_spec import EGMAdapter, EGMPoint, EGMSpec


def adapter():
    return EGMAdapter(
        lambda un, xn, z, zn, p: un,
        lambda a, z, m, p: EGMPoint(a, m, jnp.array(True)),
        2,
        ("c", "l"),
        ("a",),
    )


def test_point_shapes_and_multiple_moments():
    a = adapter()
    point = a.validate_point(
        jnp.ones(2), jnp.ones(1), jnp.empty(0), jnp.empty(0), jnp.empty(0)
    )
    assert point.u.shape == (2,) and point.u.dtype == jnp.float64
    with pytest.raises(ValueError, match="n_moments"):
        replace(a, n_moments=3).validate_point(
            jnp.ones(2), jnp.ones(1), jnp.empty(0), jnp.empty(0), jnp.empty(0)
        )
    with pytest.raises(ValueError, match="invalid"):
        replace(
            a, invert=lambda a, z, m, p: EGMPoint(a, m, jnp.array(False))
        ).validate_point(
            jnp.ones(2), jnp.ones(1), jnp.empty(0), jnp.empty(0), jnp.empty(0)
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tolerance=0),
        dict(max_iterations=True),
        dict(damping=0),
        dict(regrid_boundary="clamp"),
        dict(quadrature_degree=()),
        dict(initialization="zeros"),
    ],
)
def test_invalid_spec(kwargs):
    with pytest.raises(ValueError):
        EGMSpec(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(x_names=("a", "b")),
        dict(control_names=()),
        dict(coordinate="post_decision"),
        dict(n_moments=0),
    ],
)
def test_invalid_adapter(kwargs):
    with pytest.raises(ValueError):
        replace(adapter(), **kwargs)
