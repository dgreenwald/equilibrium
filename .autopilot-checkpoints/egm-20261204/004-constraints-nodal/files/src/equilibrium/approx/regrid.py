"""Scalar irregular-grid interpolation, separate from fixed policy projection."""

from __future__ import annotations

from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray


class RegridResult(NamedTuple):
    values: jax.Array
    valid_grid: jax.Array
    uncovered: jax.Array
    max_extrapolation: jax.Array


def validate_grid(grid: ArrayLike, name: str = "grid") -> NDArray[np.float64]:
    """Copy a finite, strictly increasing scalar grid without sorting it."""
    grid = np.array(grid, dtype=np.float64, copy=True)
    if grid.ndim != 1 or len(grid) < 2:
        raise ValueError(f"{name} must be a vector with at least two nodes")
    if not np.all(np.isfinite(grid)) or not np.all(np.diff(grid) > 0):
        raise ValueError(f"{name} must be finite and strictly increasing")
    grid.setflags(write=False)
    return grid


def linear_regrid(
    x: jax.Array,
    values: jax.Array,
    targets: jax.Array,
    *,
    boundary: Literal["error", "linear"] = "error",
) -> RegridResult:
    """Interpolate vector ordinates with runtime validity and coverage masks.

    Invalid grids and, under ``error``, uncovered targets produce NaNs. The
    caller must inspect masks before accepting an update. Explicit ``linear``
    extrapolation uses the first/last segment; endpoint clamping is never used.
    Shapes are (A,), (A,U), and (T,), retaining singleton control dimensions.
    """
    if boundary not in ("error", "linear"):
        raise ValueError("boundary must be 'error' or 'linear'")
    x, values, targets = jnp.asarray(x), jnp.asarray(values), jnp.asarray(targets)
    if (
        x.ndim != 1
        or x.shape[0] < 2
        or values.ndim != 2
        or values.shape[0] != x.shape[0]
    ):
        raise ValueError("expected abscissae (A,) and ordinates (A,U), A >= 2")
    if targets.ndim != 1:
        raise ValueError("targets must be a vector")
    valid = (
        jnp.all(jnp.isfinite(x))
        & jnp.all(jnp.diff(x) > 0)
        & jnp.all(jnp.isfinite(values))
    )
    index = jnp.clip(jnp.searchsorted(x, targets, side="right") - 1, 0, len(x) - 2)
    fraction = (targets - x[index]) / (x[index + 1] - x[index])
    result = values[index] + fraction[:, None] * (values[index + 1] - values[index])
    excess = jnp.maximum(jnp.maximum(x[0] - targets, targets - x[-1]), 0)
    uncovered = (excess > 1e-12 * jnp.maximum(1.0, x[-1] - x[0])) | ~jnp.isfinite(
        targets
    )
    usable = valid & jnp.isfinite(targets)
    if boundary == "error":
        usable = usable & ~uncovered
    return RegridResult(
        jnp.where(usable[:, None], result, jnp.nan),
        valid,
        uncovered,
        jnp.max(excess, initial=0.0),
    )
