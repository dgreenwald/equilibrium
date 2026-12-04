"""Immutable, array-only boundary for Chebyshev policy evaluation."""

from __future__ import annotations

from typing import NamedTuple

import jax
import numpy as np
from numpy.typing import ArrayLike

from ..approx import JaxApproximationData, evaluate_jax


class PolicyData(NamedTuple):
    approximation: JaxApproximationData
    coefficients: jax.Array


def evaluate_policy(policy: PolicyData, states: ArrayLike, n_states: int) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    if states.ndim not in (1, 2) or states.shape[-1] != n_states:
        raise ValueError("states must have shape (n_states,) or (n_eval, n_states)")
    if not np.all(np.isfinite(states)):
        raise ValueError("states must be finite")
    return np.asarray(evaluate_jax(*policy, states))
