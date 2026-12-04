"""Shared immutable setup and arbitrary-point forward-model evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ..approx import Function, JaxApproximationData, evaluate_jax, make_jax_data
from .quadrature import (
    JaxExogenousProcess,
    JaxQuadratureRule,
    QuadratureRule,
    next_exogenous_states_jax,
)

if TYPE_CHECKING:
    from ..model import Model


@dataclass(frozen=True)
class NonlinearSetup:
    approximation: Function
    approximation_data: JaxApproximationData
    basis_inverse: jax.Array
    points: jax.Array
    params: jax.Array
    process: JaxExogenousProcess
    rule: JaxQuadratureRule
    domain_lb: jax.Array
    domain_ub: jax.Array
    n_controls: int
    n_x: int
    n_z: int


def prepare_approximation(
    approximation: Function, n_states: int, lower: ArrayLike, upper: ArrayLike
) -> tuple[JaxApproximationData, jax.Array, jax.Array]:
    """Prepare immutable evaluator data and a NumPy-built nodal projection."""
    if approximation.scheme.dimension != n_states:
        raise ValueError("approximation dimension must match the state dimension")
    if not (
        np.array_equal(approximation.lb, lower)
        and np.array_equal(approximation.ub, upper)
    ):
        raise ValueError("approximation bounds must match the resolved domain")
    inverse = np.array(approximation.scheme.basis_inverse, copy=True)
    if not np.all(np.isfinite(inverse)):
        raise ValueError("approximation basis inverse must be finite")
    return (
        make_jax_data(approximation),
        jnp.asarray(inverse),
        jnp.array(approximation.get_grid_points()),
    )


def initial_policy(
    setup: NonlinearSetup,
    model: Model,
    initialization: str,
    initial_coefficients: ArrayLike | None,
) -> jax.Array:
    shape = (setup.basis_inverse.shape[0], setup.n_controls)
    if initial_coefficients is not None:
        coefficients = np.array(initial_coefficients, dtype=np.float64, copy=True)
        if coefficients.shape != shape or not np.all(np.isfinite(coefficients)):
            raise ValueError(f"initial_coefficients must be finite with shape {shape}")
        return jnp.asarray(coefficients)
    values = jnp.broadcast_to(
        jnp.asarray(model.steady_components["u"]),
        (setup.points.shape[0], setup.n_controls),
    )
    if initialization == "linear":
        linear = model.linear_mod
        if linear is None:
            raise RuntimeError("linearized model is unavailable")
        gx, gz = np.asarray(linear.G_x), np.asarray(linear.G_z)
        if gx.shape != (setup.n_controls, setup.n_x) or gz.shape != (
            setup.n_controls,
            setup.n_z,
        ):
            raise ValueError("linear control policy matrices have incompatible shapes")
        if not (np.all(np.isfinite(gx)) and np.all(np.isfinite(gz))):
            raise ValueError("linear control policy matrices must be finite")
        values = (
            values
            + (setup.points[:, : setup.n_x] - jnp.asarray(model.steady_components["x"]))
            @ gx.T
        )
        values = (
            values
            + (setup.points[:, setup.n_x :] - jnp.asarray(model.steady_components["z"]))
            @ gz.T
        )
    return setup.basis_inverse @ values


def validate_quadrature(rule: QuadratureRule, n_innovations: int) -> JaxQuadratureRule:

    if not isinstance(rule, QuadratureRule):
        raise TypeError("quadrature_rule must be a QuadratureRule")
    if rule.nodes.shape[1] != n_innovations:
        raise ValueError("quadrature innovation dimension must match the process")
    return rule.as_jax()


def resolve_quadrature(
    n_innovations: int,
    rule: QuadratureRule | None,
    *,
    kind: str,
    degree: int | tuple[int, ...],
    level: int,
    max_nodes: int | None,
) -> JaxQuadratureRule:
    from .colloc_spec import _normalize_dimension_integers
    from .quadrature import (
        deterministic_quadrature,
        smolyak_gauss_hermite,
        tensor_gauss_hermite,
    )

    if rule is None:
        if n_innovations == 0:
            rule = deterministic_quadrature()
        elif kind == "tensor":
            degrees = _normalize_dimension_integers(
                degree, n_innovations, "quadrature_degree", minimum=1
            )
            rule = tensor_gauss_hermite(degrees, max_nodes=max_nodes)
        else:
            rule = smolyak_gauss_hermite(n_innovations, level, max_nodes=max_nodes)
    return validate_quadrature(rule, n_innovations)


class _ResidualData(NamedTuple):
    approximation: JaxApproximationData
    points: jax.Array
    params: jax.Array
    process: JaxExogenousProcess
    rule: JaxQuadratureRule
    lower: jax.Array
    upper: jax.Array


class _Residuals(NamedTuple):
    point: Callable
    batched: Callable
    diagnostics: Callable
    raw_point: Callable | None = None
    raw_batched: Callable | None = None
    data: _ResidualData | None = None
    at_points: Callable | None = None
    inspect_points: Callable | None = None
    validity: Callable | None = None
    expectation: Callable | None = None


def _build_residuals(
    model: Model, setup: NonlinearSetup, *, jit: bool = True
) -> _Residuals:
    """Keep immutable arrays dynamic and close over only callables/dimensions."""
    transition, expectations, optimality = (
        model.transition,
        model.expectations,
        model.optimality,
    )
    nx = setup.n_x
    arrays = _ResidualData(
        setup.approximation_data,
        setup.points,
        setup.params,
        setup.process,
        setup.rule,
        setup.domain_lb,
        setup.domain_ub,
    )

    def next_states(u, state, data):
        x, z = state[:nx], state[nx:]
        xn = transition(u, x, z, data.params)
        zn = next_exogenous_states_jax(data.process, z, data.rule.nodes)
        return jnp.concatenate((jnp.broadcast_to(xn, (zn.shape[0], nx)), zn), axis=1)

    def quantities(u, state, coefficients, data):
        x, z = state[:nx], state[nx:]
        states = next_states(u, state, data)
        un = evaluate_jax(data.approximation, coefficients, states)
        integrands = jax.vmap(
            lambda v, s: expectations(u, x, z, v, s[:nx], s[nx:], data.params)
        )(un, states)
        return states, un, integrands

    def expectation(u, state, coefficients, data):
        return data.rule.weights @ quantities(u, state, coefficients, data)[2]

    def point(u, state, coefficients, data):
        x, z = state[:nx], state[nx:]
        return optimality(
            u, x, z, expectation(u, state, coefficients, data), data.params
        )

    def batched(coefficients, data):
        # vmap fuses point and quadrature axes without Python row loops.
        values = evaluate_jax(data.approximation, coefficients, data.points)
        return jax.vmap(point, in_axes=(0, 0, None, None))(
            values, data.points, coefficients, data
        )

    def at_points(coefficients, points, data, controls=None):
        values = (
            evaluate_jax(data.approximation, coefficients, points)
            if controls is None
            else controls
        )
        return jax.vmap(point, in_axes=(0, 0, None, None))(
            values, points, coefficients, data
        )

    def inspect_points(coefficients, points, data, controls=None):
        values = (
            evaluate_jax(data.approximation, coefficients, points)
            if controls is None
            else controls
        )
        states, un, integrands = jax.vmap(quantities, in_axes=(0, 0, None, None))(
            values, points, coefficients, data
        )
        finite_states = jnp.all(jnp.isfinite(states), axis=-1)
        invalid = (
            ~jnp.all(jnp.isfinite(values), axis=-1)
            | ~jnp.all(jnp.isfinite(points), axis=-1)
            | ~jnp.all(finite_states, axis=-1)
            | ~jnp.all(jnp.isfinite(un), axis=(1, 2))
            | ~jnp.all(jnp.isfinite(integrands), axis=(1, 2))
        )
        widths = data.upper - data.lower
        violation = jnp.maximum(
            jnp.maximum((data.lower - states) / widths, (states - data.upper) / widths),
            0.0,
        )
        violation = jnp.where(finite_states[..., None], violation, 0.0)
        return (
            jnp.max(violation),
            jnp.sum(jnp.any(violation > 1e-12, axis=-1)),
            jnp.sum(~finite_states),
            jnp.sum(invalid),
        )

    def diagnostics(coefficients, data):
        return inspect_points(coefficients, data.points, data)[:2]

    def validity(coefficients, data):
        return inspect_points(coefficients, data.points, data)[3] == 0

    functions = tuple(
        partial(jax.jit(f) if jit else f, data=arrays)
        for f in (point, batched, diagnostics)
    )

    def bind(f):
        return partial(jax.jit(f) if jit else f, data=arrays)

    return _Residuals(
        functions[0],
        functions[1],
        functions[2],
        point,
        batched,
        arrays,
        bind(at_points),
        bind(inspect_points),
        bind(validity),
        bind(expectation),
    )
