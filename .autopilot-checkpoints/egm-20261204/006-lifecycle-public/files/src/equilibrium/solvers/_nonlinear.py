"""Shared immutable setup and arbitrary-point forward-model evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ..approx import Function, JaxApproximationData, make_jax_data
from ..approx.nodal import JaxNodalData, NodalGrid
from ._policy import evaluate_policy_jax as evaluate_jax
from .markov import JaxMarkovProcess, markov_conditional
from .quadrature import (
    ExogenousProcess,
    JaxExogenousProcess,
    JaxQuadratureRule,
    QuadratureRule,
    exogenous_process_from_model,
    next_exogenous_states_jax,
)

if TYPE_CHECKING:
    from ..model import Model


@dataclass(frozen=True)
class NonlinearDimensions:
    n_controls: int
    n_x: int
    n_z: int
    control_names: tuple[str, ...]
    x_names: tuple[str, ...]
    z_names: tuple[str, ...]

    @property
    def n_states(self) -> int:
        return self.n_x + self.n_z

    @property
    def state_names(self) -> tuple[str, ...]:
        return self.x_names + self.z_names


def validate_nonlinear_model(
    model: Model, *, require_steady: bool = True
) -> NonlinearDimensions:
    """Validate model lifecycle and return ordered collocation dimensions."""

    if (
        getattr(model, "inner_functions", None) is None
        or getattr(model, "var_lists", None) is None
        or not hasattr(model, "N")
    ):
        raise RuntimeError("model must be finalized before collocation setup")
    if require_steady and not getattr(model, "_steady_solved", False):
        raise RuntimeError("model steady state must be solved before collocation setup")

    var_lists = model.var_lists
    if var_lists is None:  # lifecycle validation above
        raise RuntimeError("model variable lists are unavailable")
    try:
        control_names = tuple(var_lists["u"])
        x_names = tuple(var_lists["x"])
        z_names = tuple(var_lists["z"])
        n_controls = int(model.N["u"])
        n_x = int(model.N["x"])
        n_z = int(model.N["z"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("model has invalid collocation variable metadata") from error

    metadata = (
        ("controls", control_names, n_controls),
        ("endogenous states", x_names, n_x),
        ("exogenous states", z_names, n_z),
    )
    for label, names, size in metadata:
        if size < 0 or len(names) != size or len(set(names)) != len(names):
            raise RuntimeError(f"model has inconsistent {label} metadata")

    try:
        exogenous_names = tuple(model.exog_list)
    except (AttributeError, TypeError) as error:
        raise RuntimeError("model must provide an iterable exog_list") from error
    if z_names != exogenous_names:
        raise RuntimeError("model exogenous variable order must match model.exog_list")
    if n_controls == 0:
        raise ValueError("collocation requires at least one control variable")
    if n_x + n_z == 0:
        raise ValueError(
            "collocation requires at least one dynamic state; use solve_steady() "
            "for a static model"
        )

    if require_steady:
        steady_components = getattr(model, "steady_components", None)
        if not isinstance(steady_components, dict):
            raise RuntimeError("model steady-state components are unavailable")
        for name, component_size in (
            ("u", n_controls),
            ("x", n_x),
            ("z", n_z),
            ("params", None),
        ):
            if name not in steady_components:
                raise RuntimeError(
                    f"model steady-state component {name!r} is unavailable"
                )
            array = np.asarray(steady_components[name])
            if array.ndim != 1 or (
                component_size is not None and array.shape != (component_size,)
            ):
                raise RuntimeError(
                    f"model steady-state component {name!r} has an invalid shape"
                )
            if not np.all(np.isfinite(array)):
                raise RuntimeError(
                    f"model steady-state component {name!r} must be finite"
                )

    return NonlinearDimensions(
        n_controls=n_controls,
        n_x=n_x,
        n_z=n_z,
        control_names=control_names,
        x_names=x_names,
        z_names=z_names,
    )


def pack_parameters(
    model: Model, parameters: ArrayLike | Mapping[str, float] | None = None
) -> jax.Array:
    """Freeze explicit base parameters in compiled order; derived rules stay compiled."""
    assert model.var_lists is not None
    names = tuple(model.var_lists["params"])
    if parameters is None or isinstance(parameters, Mapping):
        values = dict(model.params)
        if parameters is not None:
            unknown = set(parameters) - set(names)
            if unknown:
                raise ValueError(
                    f"unknown or derived parameter overrides: {sorted(unknown)}"
                )
            values.update(parameters)
        try:
            parameters = [values[n] for n in names]
        except KeyError as error:
            raise ValueError(f"missing explicit parameter {error.args[0]!r}") from error
    params = np.array(parameters, dtype=np.float64, copy=True)
    if params.shape != (len(names),) or not np.all(np.isfinite(params)):
        raise ValueError("parameters must be a finite vector in finalized model order")
    return jnp.array(params)


def _resolve_exogenous_process(
    model: Model,
    dimensions: NonlinearDimensions,
    process: ExogenousProcess | None,
) -> ExogenousProcess:
    """Resolve process data and enforce the model's exogenous ordering."""

    resolved = (
        (
            getattr(model, "_nonlinear_process", None)
            or exogenous_process_from_model(model)
        )
        if process is None
        else process
    )
    if not isinstance(resolved, ExogenousProcess):
        raise TypeError("process must be an ExogenousProcess")
    if resolved.names != dimensions.z_names:
        raise ValueError("process names must match model.exog_list in the same order")
    return resolved


@dataclass(frozen=True)
class NonlinearSetup:
    approximation: Function | NodalGrid
    approximation_data: JaxApproximationData | JaxNodalData
    basis_inverse: jax.Array
    points: jax.Array
    params: jax.Array
    process: JaxExogenousProcess | JaxMarkovProcess
    rule: JaxQuadratureRule
    domain_lb: jax.Array
    domain_ub: jax.Array
    n_controls: int
    n_x: int
    n_z: int


def prepare_approximation(
    approximation: Function | NodalGrid,
    n_states: int,
    lower: ArrayLike,
    upper: ArrayLike,
) -> tuple[JaxApproximationData | JaxNodalData, jax.Array, jax.Array]:
    """Prepare immutable evaluator data and a NumPy-built nodal projection."""
    if isinstance(approximation, NodalGrid):
        if len(approximation.lb) != n_states:
            raise ValueError("nodal grid dimension must match the state dimension")
        return (
            approximation.as_jax(),
            jnp.empty((0, 0)),
            jnp.array(approximation.get_grid_points()),
        )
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
    shape = (setup.points.shape[0], setup.n_controls)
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
    return (
        values
        if isinstance(setup.approximation, NodalGrid)
        else setup.basis_inverse @ values
    )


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
    approximation: JaxApproximationData | JaxNodalData
    points: jax.Array
    params: jax.Array
    process: JaxExogenousProcess | JaxMarkovProcess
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


def snapshot_model(model: Model) -> Model:
    """Bind model methods to copied metadata and the current compiled functions."""
    from copy import copy, deepcopy
    from types import SimpleNamespace

    snapshot = copy(model)
    snapshot.var_lists = deepcopy(model.var_lists)
    snapshot.N = dict(model.N)
    snapshot.params = deepcopy(model.params)
    inner = model.inner_functions
    if hasattr(inner, "__dict__"):
        snapshot.inner_functions = SimpleNamespace(**vars(inner))
    if hasattr(model, "core_var_types"):
        snapshot.core_var_types = list(model.core_var_types)
    return snapshot


def _build_residuals(
    model: Model, setup: NonlinearSetup, *, jit: bool = True
) -> _Residuals:
    """Keep immutable arrays dynamic and close over only callables/dimensions."""
    model = snapshot_model(model)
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

    def conditional(z, data):
        if isinstance(data.process, JaxMarkovProcess):
            return markov_conditional(data.process, z)
        return (
            next_exogenous_states_jax(data.process, z, data.rule.nodes),
            data.rule.weights,
        )

    def next_states(u, state, data):
        x, z = state[:nx], state[nx:]
        xn = transition(u, x, z, data.params)
        zn, _ = conditional(z, data)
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
        return (
            conditional(state[nx:], data)[1]
            @ quantities(u, state, coefficients, data)[2]
        )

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
        valid_weights = jax.vmap(
            lambda s: jnp.all(jnp.isfinite(conditional(s[nx:], data)[1]))
        )(points)
        invalid = (
            ~valid_weights
            | ~jnp.all(jnp.isfinite(values), axis=-1)
            | ~jnp.all(jnp.isfinite(points), axis=-1)
            | ~jnp.all(finite_states, axis=-1)
            | ~jnp.all(jnp.isfinite(un), axis=(1, 2))
            | ~jnp.all(jnp.isfinite(integrands), axis=(1, 2))
        )
        widths = jnp.where(data.upper > data.lower, data.upper - data.lower, 1.0)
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
