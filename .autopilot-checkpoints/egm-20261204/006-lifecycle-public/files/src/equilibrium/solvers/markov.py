"""Finite-state conditional integration with explicit row/states ordering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike


class JaxMarkovProcess(NamedTuple):
    states: jax.Array
    transition: jax.Array


@dataclass(frozen=True)
class MarkovProcess:
    """P[i,j] = Pr(z'=states[j] | z=states[i]); states are categorical rows."""

    names: tuple[str, ...]
    states: ArrayLike
    transition: ArrayLike

    def __post_init__(self) -> None:
        names = tuple(self.names)
        states = np.array(self.states, dtype=np.float64, copy=True)
        transition = np.array(self.transition, dtype=np.float64, copy=True)
        if (
            not names
            or len(set(names)) != len(names)
            or any(not isinstance(n, str) or not n for n in names)
        ):
            raise ValueError("Markov names must be unique nonempty strings")
        if states.ndim != 2 or states.shape[1] != len(names) or len(states) < 1:
            raise ValueError("states must have shape (n_states, len(names))")
        if not np.all(np.isfinite(states)) or len(np.unique(states, axis=0)) != len(
            states
        ):
            raise ValueError("Markov state rows must be finite and unique")
        if transition.shape != (len(states), len(states)) or not np.all(
            np.isfinite(transition)
        ):
            raise ValueError(
                "transition must be a finite square matrix matching state rows"
            )
        if np.any(transition < 0) or not np.allclose(
            transition.sum(axis=1), 1, rtol=0, atol=1e-12
        ):
            raise ValueError("transition must be nonnegative and row stochastic")
        states.setflags(write=False)
        transition.setflags(write=False)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "transition", transition)

    def as_jax(self) -> JaxMarkovProcess:
        return JaxMarkovProcess(jnp.array(self.states), jnp.array(self.transition))


def markov_conditional(
    process: JaxMarkovProcess, z: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Exact categorical lookup; unknown states yield invalid weights."""
    matches = jnp.all(process.states == z, axis=1)
    index = jnp.argmax(matches)
    return process.states, jnp.where(
        jnp.any(matches), process.transition[index], jnp.nan
    )


def rouwenhorst(
    rho: float,
    sigma: float,
    n_states: int,
    *,
    name: str = "log_income",
    mean: float = 0.0,
) -> MarkovProcess:
    """Discretize a scalar AR(1); returned values are levels of that AR(1).

    For log-income dynamics, exponentiate these states in the budget equation.
    Sigma is innovation standard deviation, not stationary standard deviation.
    """
    from .colloc_spec import _validate_integer

    _validate_integer(n_states, "n_states", minimum=2)
    if (
        not np.isfinite(rho)
        or not -1 < rho < 1
        or not np.isfinite(sigma)
        or sigma <= 0
        or not np.isfinite(mean)
    ):
        raise ValueError("require finite |rho|<1, sigma>0, and mean")
    p = (1 + rho) / 2
    matrix = np.array([[p, 1 - p], [1 - p, p]])
    for n in range(3, n_states + 1):
        old = matrix
        matrix = np.zeros((n, n))
        matrix[:-1, :-1] += p * old
        matrix[:-1, 1:] += (1 - p) * old
        matrix[1:, :-1] += (1 - p) * old
        matrix[1:, 1:] += p * old
        matrix[1:-1] /= 2
    width = np.sqrt(n_states - 1) * sigma / np.sqrt(1 - rho * rho)
    return MarkovProcess(
        (name,), np.linspace(mean - width, mean + width, n_states)[:, None], matrix
    )
