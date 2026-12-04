"""Global Chebyshev collocation with explicit, stateless JAX policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ..approx import (
    Function,
    JaxApproximationData,
    evaluate_jax,
    make_jax_data,
    make_smolyak_chebyshev,
    make_tensor_chebyshev,
)
from .colloc_spec import (
    CollocationSpec,
    _normalize_dimension_integers,
    _resolve_collocation_prerequisites,
)
from .quadrature import (
    ExogenousProcess,
    JaxExogenousProcess,
    JaxQuadratureRule,
    QuadratureRule,
    deterministic_quadrature,
    next_exogenous_states_jax,
    smolyak_gauss_hermite,
    tensor_gauss_hermite,
)

if TYPE_CHECKING:
    from ..model import Model


@dataclass(frozen=True)
class _CollocationSetup:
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


def _prepare_collocation(
    model: Model,
    spec: CollocationSpec,
    *,
    approximation: Function | None = None,
    quadrature_rule: QuadratureRule | None = None,
    process: ExogenousProcess | None = None,
    initial_coefficients: ArrayLike | None = None,
) -> tuple[_CollocationSetup, jax.Array]:
    if not jax.config.x64_enabled:
        raise ValueError("collocation requires jax_enable_x64=True")
    if approximation is not None and not isinstance(approximation, Function):
        raise TypeError("approximation must be an equilibrium.approx.Function")
    if approximation is not None:
        defaults = CollocationSpec()
        for name in ("approximation", "max_levels", "max_total_level", "tensor_points"):
            if getattr(spec, name) != getattr(defaults, name):
                raise ValueError(f"custom approximation conflicts with {name}")
    pre = _resolve_collocation_prerequisites(
        model,
        spec,
        process=process,
        approximation=approximation,
        initial_coefficients_provided=initial_coefficients is not None,
    )
    dim = pre.dimensions
    lower, upper = pre.domain.lower, pre.domain.upper
    if approximation is None:
        kwargs = dict(dimension=dim.n_states, lb=lower, ub=upper)
        if spec.approximation == "smolyak_chebyshev":
            levels = _normalize_dimension_integers(
                spec.max_levels, dim.n_states, "max_levels", minimum=0
            )
            approximation = make_smolyak_chebyshev(
                **kwargs, max_levels=levels, max_total_level=spec.max_total_level
            )
        else:
            points = _normalize_dimension_integers(
                spec.tensor_points, dim.n_states, "tensor_points", minimum=1
            )
            approximation = make_tensor_chebyshev(**kwargs, n_points=points)
    if approximation.scheme.dimension != dim.n_states:
        raise ValueError("approximation dimension must match the state dimension")
    if not (
        np.array_equal(approximation.lb, lower)
        and np.array_equal(approximation.ub, upper)
    ):
        raise ValueError("approximation bounds must match the resolved domain")
    data = make_jax_data(approximation)
    inverse = np.array(approximation.scheme.basis_inverse, copy=True)
    if not np.all(np.isfinite(inverse)):
        raise ValueError("approximation basis inverse must be finite")
    n_innovations = pre.process.innovation_impact.shape[1]
    if quadrature_rule is None:
        if n_innovations == 0:
            quadrature_rule = deterministic_quadrature()
        elif spec.quadrature_kind == "tensor":
            degrees = _normalize_dimension_integers(
                spec.quadrature_degree, n_innovations, "quadrature_degree", minimum=1
            )
            quadrature_rule = tensor_gauss_hermite(
                degrees, max_nodes=spec.quadrature_max_nodes
            )
        else:
            quadrature_rule = smolyak_gauss_hermite(
                n_innovations,
                spec.quadrature_level,
                max_nodes=spec.quadrature_max_nodes,
            )
    if not isinstance(quadrature_rule, QuadratureRule):
        raise TypeError("quadrature_rule must be a QuadratureRule")
    if quadrature_rule.nodes.shape[1] != n_innovations:
        raise ValueError("quadrature innovation dimension must match the process")
    setup = _CollocationSetup(
        approximation,
        data,
        jnp.asarray(inverse),
        jnp.array(approximation.get_grid_points()),
        jnp.array(np.array(model.steady_components["params"], copy=True)),
        pre.process.as_jax(),
        quadrature_rule.as_jax(),
        jnp.array(lower),
        jnp.array(upper),
        dim.n_controls,
        dim.n_x,
        dim.n_z,
    )
    shape = (inverse.shape[0], dim.n_controls)
    if initial_coefficients is not None:
        coefficients = np.array(initial_coefficients, dtype=np.float64, copy=True)
        if coefficients.shape != shape or not np.all(np.isfinite(coefficients)):
            raise ValueError(f"initial_coefficients must be finite with shape {shape}")
        return setup, jnp.asarray(coefficients)
    values = jnp.broadcast_to(
        jnp.asarray(model.steady_components["u"]),
        (setup.points.shape[0], dim.n_controls),
    )
    if spec.initialization == "linear":
        gx = np.asarray(model.linear_mod.G_x)
        gz = np.asarray(model.linear_mod.G_z)
        if gx.shape != (dim.n_controls, dim.n_x) or gz.shape != (
            dim.n_controls,
            dim.n_z,
        ):
            raise ValueError("linear control policy matrices have incompatible shapes")
        if not (np.all(np.isfinite(gx)) and np.all(np.isfinite(gz))):
            raise ValueError("linear control policy matrices must be finite")
        values = (
            values
            + (setup.points[:, : dim.n_x] - jnp.asarray(model.steady_components["x"]))
            @ gx.T
        )
        values = (
            values
            + (setup.points[:, dim.n_x :] - jnp.asarray(model.steady_components["z"]))
            @ gz.T
        )
    return setup, setup.basis_inverse @ values


class _Residuals(NamedTuple):
    point: Callable
    batched: Callable
    diagnostics: Callable


def _build_residuals(
    model: Model, setup: _CollocationSetup, *, jit: bool = True
) -> _Residuals:
    """Share timing, integration and extrapolation between all algorithms."""
    transition, expectations, optimality = (
        model.transition,
        model.expectations,
        model.optimality,
    )
    nx = setup.n_x

    def next_states(u, state):
        x, z = state[:nx], state[nx:]
        xn = transition(u, x, z, setup.params)
        zn = next_exogenous_states_jax(setup.process, z, setup.rule.nodes)
        return jnp.concatenate((jnp.broadcast_to(xn, (zn.shape[0], nx)), zn), axis=1)

    def point(u, state, coefficients):
        x, z = state[:nx], state[nx:]
        states = next_states(u, state)
        un = evaluate_jax(setup.approximation_data, coefficients, states)
        integrands = jax.vmap(
            lambda v, s: expectations(u, x, z, v, s[:nx], s[nx:], setup.params)
        )(un, states)
        integrated = setup.rule.weights @ integrands
        return optimality(u, x, z, integrated, setup.params)

    def batched(coefficients):
        # vmap fuses point and quadrature axes without Python row loops.
        values = evaluate_jax(setup.approximation_data, coefficients, setup.points)
        return jax.vmap(point, in_axes=(0, 0, None))(values, setup.points, coefficients)

    def diagnostics(coefficients):
        values = evaluate_jax(setup.approximation_data, coefficients, setup.points)
        states = jax.vmap(next_states)(values, setup.points)
        widths = setup.domain_ub - setup.domain_lb
        violation = jnp.maximum(
            jnp.maximum(
                (setup.domain_lb - states) / widths, (states - setup.domain_ub) / widths
            ),
            0.0,
        )
        return jnp.max(violation), jnp.sum(jnp.any(violation > 1e-12, axis=-1))

    functions = (point, batched, diagnostics)
    return _Residuals(*(jax.jit(f) if jit else f for f in functions))
