"""Immutable, array-only boundary for Chebyshev policy evaluation."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ..approx import Function, JaxApproximationData, evaluate_jax
from ..approx.nodal import JaxNodalData, NodalGrid, evaluate_nodal


class PolicyData(NamedTuple):
    approximation: JaxApproximationData | JaxNodalData
    coefficients: jax.Array


def evaluate_policy(policy: PolicyData, states: ArrayLike, n_states: int) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    if states.ndim not in (1, 2) or states.shape[-1] != n_states:
        raise ValueError("states must have shape (n_states,) or (n_eval, n_states)")
    if not np.all(np.isfinite(states)):
        raise ValueError("states must be finite")
    return np.asarray(evaluate_policy_jax(*policy, jnp.asarray(states)))


def evaluate_policy_jax(
    data: JaxApproximationData | JaxNodalData,
    coefficients: jax.Array,
    states: jax.Array,
) -> jax.Array:
    return (
        evaluate_nodal(data, coefficients, states)
        if isinstance(data, JaxNodalData)
        else evaluate_jax(data, coefficients, states)
    )


def prepare_policy(
    function: Function | NodalGrid,
    coefficients: ArrayLike,
    n_states: int,
    n_controls: int,
    lower: ArrayLike,
    upper: ArrayLike,
) -> tuple[Function | NodalGrid, np.ndarray, PolicyData]:
    """Copy and validate a Chebyshev policy payload for host-facing results."""
    from copy import deepcopy

    import jax.numpy as jnp

    from ..approx import make_jax_data
    from .colloc_spec import _immutable_float_array

    function = deepcopy(function)
    coefficients = _immutable_float_array(coefficients, "coefficients")
    data: JaxApproximationData | JaxNodalData
    if isinstance(function, NodalGrid):
        data = function.as_jax()
        n_basis = len(function.get_grid_points())
        dimension = len(function.axes)
    else:
        data = make_jax_data(function)
        n_basis = function.scheme.basis_inverse.shape[0]
        dimension = data.dimension
    if dimension != n_states or not (
        np.array_equal(function.lb, lower) and np.array_equal(function.ub, upper)
    ):
        raise ValueError("policy function domain must match the result domain")
    if coefficients.shape != (n_basis, n_controls):
        raise ValueError("result coefficients must have shape (n_basis, n_controls)")
    if isinstance(function, Function):
        function.coefficients = coefficients.copy()
    return function, coefficients, PolicyData(data, jnp.array(coefficients))
