"""Immutable tensor nodal grids and stateless multilinear JAX evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from .regrid import validate_grid


class JaxNodalData(NamedTuple):
    axes: tuple[jax.Array, ...]


@dataclass(frozen=True)
class NodalGrid:
    """A scalar endogenous grid followed by ordered continuous exogenous axes."""

    x: ArrayLike
    z_axes: tuple[ArrayLike, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", validate_grid(self.x, "x"))
        object.__setattr__(
            self, "z_axes", tuple(validate_grid(z, "z axis") for z in self.z_axes)
        )

    @property
    def axes(self) -> tuple[np.ndarray, ...]:
        return tuple(np.asarray(a) for a in (self.x,) + self.z_axes)

    @property
    def lb(self) -> np.ndarray:
        return np.array([a[0] for a in self.axes])

    @property
    def ub(self) -> np.ndarray:
        return np.array([a[-1] for a in self.axes])

    def get_grid_points(self) -> np.ndarray:
        return np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1).reshape(
            -1, len(self.axes)
        )

    def as_jax(self) -> JaxNodalData:
        return JaxNodalData(tuple(jnp.array(a) for a in self.axes))


def evaluate_nodal(
    data: JaxNodalData, values: jax.Array, states: jax.Array
) -> jax.Array:
    """Piecewise multilinear evaluation; deliberate extrapolation is linear.

    Values follow the grid's fixed row ordering. Interval indices are clipped
    but interpolation weights are not, so endpoint clamping never occurs.
    """
    states, values = jnp.asarray(states), jnp.asarray(values)
    single = states.ndim == 1
    points = states[None, :] if single else states
    if points.ndim != 2 or points.shape[1] != len(data.axes):
        raise ValueError("states must match the nodal grid dimension")
    n_nodes = np.prod([len(a) for a in data.axes])
    if values.ndim != 2 or values.shape[0] != n_nodes:
        raise ValueError("values must have shape (n_nodes, n_controls)")
    indices, weights = [], []
    for d, axis in enumerate(data.axes):
        ix = jnp.clip(
            jnp.searchsorted(axis, points[:, d], side="right") - 1, 0, len(axis) - 2
        )
        indices.append(ix)
        weights.append((points[:, d] - axis[ix]) / (axis[ix + 1] - axis[ix]))
    result = jnp.zeros((len(points), values.shape[1]), dtype=values.dtype)
    for corner in product((0, 1), repeat=len(data.axes)):
        index = jnp.zeros(len(points), dtype=jnp.int32)
        weight = jnp.ones(len(points))
        for d, side in enumerate(corner):
            index = index * len(data.axes[d]) + indices[d] + side
            weight = weight * (weights[d] if side else 1 - weights[d])
        result = result + weight[:, None] * values[index]
    result = jnp.where(jnp.all(jnp.isfinite(points), axis=1)[:, None], result, jnp.nan)
    return result[0] if single else result
