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
    categories: jax.Array | None = None


@dataclass(frozen=True)
class NodalGrid:
    """A scalar endogenous grid followed by ordered continuous exogenous axes."""

    x: ArrayLike
    z_axes: tuple[ArrayLike, ...] = ()
    categories: ArrayLike | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", validate_grid(self.x, "x"))
        object.__setattr__(
            self, "z_axes", tuple(validate_grid(z, "z axis") for z in self.z_axes)
        )

        if self.categories is not None:
            categories = np.array(self.categories, dtype=np.float64, copy=True)
            if (
                self.z_axes
                or categories.ndim != 2
                or len(categories) < 1
                or not np.all(np.isfinite(categories))
                or len(np.unique(categories, axis=0)) != len(categories)
            ):
                raise ValueError(
                    "categories must be unique finite state rows; z_axes must be empty"
                )
            categories.setflags(write=False)
            object.__setattr__(self, "categories", categories)

    @property
    def axes(self) -> tuple[np.ndarray, ...]:
        return tuple(np.asarray(a) for a in (self.x,) + self.z_axes)

    @property
    def lb(self) -> np.ndarray:
        return (
            np.r_[np.asarray(self.x)[0], np.min(self.categories, axis=0)]
            if self.categories is not None
            else np.array([a[0] for a in self.axes])
        )

    @property
    def ub(self) -> np.ndarray:
        return (
            np.r_[np.asarray(self.x)[-1], np.max(self.categories, axis=0)]
            if self.categories is not None
            else np.array([a[-1] for a in self.axes])
        )

    def get_grid_points(self) -> np.ndarray:
        if self.categories is not None:
            return np.concatenate(
                (
                    np.repeat(np.asarray(self.x), len(np.asarray(self.categories)))[
                        :, None
                    ],
                    np.tile(self.categories, (len(np.asarray(self.x)), 1)),
                ),
                axis=1,
            )
        return np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1).reshape(
            -1, len(self.axes)
        )

    def as_jax(self) -> JaxNodalData:
        return JaxNodalData(
            tuple(jnp.array(a) for a in self.axes),
            None if self.categories is None else jnp.array(self.categories),
        )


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
    if data.categories is not None:
        axis = data.axes[0]
        if points.ndim != 2 or points.shape[1] != 1 + data.categories.shape[1]:
            raise ValueError("states must match categorical nodal grid dimensions")
        if values.ndim != 2 or values.shape[0] != len(axis) * len(data.categories):
            raise ValueError("values must match categorical nodal grid nodes")
        matches = jnp.all(points[:, None, 1:] == data.categories[None, :, :], axis=-1)
        category = jnp.argmax(matches, axis=1)
        ix = jnp.clip(
            jnp.searchsorted(axis, points[:, 0], side="right") - 1, 0, len(axis) - 2
        )
        weight = (points[:, 0] - axis[ix]) / (axis[ix + 1] - axis[ix])
        lo, hi = (
            ix * len(data.categories) + category,
            (ix + 1) * len(data.categories) + category,
        )
        result = values[lo] + weight[:, None] * (values[hi] - values[lo])
        result = jnp.where(jnp.any(matches, axis=1)[:, None], result, jnp.nan)
        return result[0] if single else result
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
