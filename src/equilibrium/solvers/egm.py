"""Stationary scalar endogenous-grid iteration with explicit economic inversion."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ..approx import Function, JaxApproximationData
from ..approx.nodal import JaxNodalData, NodalGrid
from ..approx.regrid import linear_regrid, validate_grid
from ._nonlinear import (
    NonlinearSetup,
    _build_residuals,
    _Residuals,
    _resolve_exogenous_process,
    initial_policy,
    pack_parameters,
    prepare_approximation,
    resolve_quadrature,
    snapshot_model,
    validate_nonlinear_model,
)
from ._policy import PolicyData, evaluate_policy, prepare_policy
from ._policy import evaluate_policy_jax as evaluate_jax
from .colloc_spec import _immutable_float_array
from .egm_spec import EGMAdapter, EGMConstraint, EGMSpec
from .markov import MarkovProcess, markov_conditional
from .quadrature import ExogenousProcess, QuadratureRule, next_exogenous_states_jax

if TYPE_CHECKING:
    from ..model import Model


@dataclass(frozen=True)
class EGMIteration:
    iteration: int
    policy_defect: float
    residual_norm: float
    inverse_error: float
    invalid_points: int
    uncovered_targets: int
    max_regrid_extrapolation: float
    max_continuation_extrapolation: float
    binding_nodes: int = 0
    complementarity_error: float | None = None


@dataclass
class EGMResult:
    policy_function: Function | NodalGrid
    coefficients: np.ndarray
    spec: EGMSpec
    converged: bool
    failure_reason: str | None
    history: tuple[EGMIteration, ...]
    target_points: np.ndarray
    future_grid: np.ndarray
    control_names: tuple[str, ...]
    state_names: tuple[str, ...]
    model_label: str
    solution_context: _Residuals = field(repr=False)
    _policy: PolicyData = field(init=False, repr=False)
    constraint: EGMConstraint | None = field(default=None, repr=False)
    continuation_coefficients: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.control_names, self.state_names = tuple(self.control_names), tuple(
            self.state_names
        )
        self.history = tuple(self.history)
        if self.continuation_coefficients is not None:
            self.continuation_coefficients = _immutable_float_array(
                self.continuation_coefficients, "continuation_coefficients"
            )
        self.target_points = _immutable_float_array(self.target_points, "target_points")
        self.future_grid = validate_grid(self.future_grid, "future_grid")
        self.policy_function, self.coefficients, self._policy = prepare_policy(
            self.policy_function,
            self.coefficients,
            len(self.state_names),
            len(self.control_names),
            self.policy_function.lb,
            self.policy_function.ub,
        )

    @property
    def policy_data(self) -> PolicyData:
        return self._policy

    @property
    def n_iterations(self) -> int:
        return len(self.history)

    @property
    def final_residual(self) -> float:
        if self.constraint is not None:
            return float(jnp.max(self.complementarity_at(self.target_points)[0]))
        return float(jnp.max(jnp.abs(self.residuals_at(self.target_points))))

    def evaluate_states(self, states: ArrayLike) -> np.ndarray:
        return evaluate_policy(self.policy_data, states, len(self.state_names))

    def evaluate(self, x: ArrayLike, z: ArrayLike) -> np.ndarray:
        x, z = np.asarray(x), np.asarray(z)
        if (
            x.ndim not in (1, 2)
            or z.ndim != x.ndim
            or x.shape[-1] != 1
            or z.shape[-1] != len(self.state_names) - 1
        ):
            raise ValueError(
                "x and z must match the scalar endogenous and exogenous blocks"
            )
        if x.ndim == 2 and x.shape[0] != z.shape[0]:
            raise ValueError("x and z batches must have matching row counts")
        return self.evaluate_states(np.concatenate((x, z), axis=-1))

    def residuals_at(self, states: ArrayLike) -> np.ndarray:
        states = np.atleast_2d(np.asarray(states, dtype=np.float64))
        self.evaluate_states(states)
        assert self.solution_context.at_points is not None
        return np.asarray(
            self.solution_context.at_points(
                (
                    self.coefficients
                    if self.continuation_coefficients is None
                    else self.continuation_coefficients
                ),
                states,
                controls=self.evaluate_states(states),
            )
        )

    def complementarity_at(
        self, states: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-point KKT violations and binding masks, using frozen data."""
        if self.constraint is None:
            raise RuntimeError("result has no constraint diagnostics")
        states = jnp.atleast_2d(jnp.asarray(states))
        values = self.evaluate_states(states)
        residual = self.residuals_at(states)
        assert self.solution_context.data is not None
        errors, binding, feasible = _constraint_errors(
            self.constraint,
            jnp.asarray(values),
            states,
            jnp.asarray(residual),
            self.solution_context.data.params,
        )
        return np.asarray(errors), np.asarray(binding), np.asarray(feasible)


def _constraint_errors(constraint, values, states, residual, params):
    def point(u, s, r):
        d = constraint.diagnostics(u, s[:1], s[1:], r, params)
        if (
            d.slack.ndim != 1
            or d.multiplier.shape != d.slack.shape
            or d.equalities.ndim != 1
        ):
            raise ValueError(
                "complementarity requires matching vector slack/multiplier and vector equalities"
            )
        if (
            not d.slack.shape[0]
            or jnp.shape(d.feasible) != ()
            or jnp.asarray(d.feasible).dtype != jnp.bool_
        ):
            raise ValueError(
                "complementarity requires at least one pair and scalar boolean feasibility"
            )
        finite = (
            jnp.all(jnp.isfinite(d.slack))
            & jnp.all(jnp.isfinite(d.multiplier))
            & jnp.all(jnp.isfinite(d.equalities))
        )
        error = jnp.max(
            jnp.concatenate(
                (
                    -d.slack,
                    -d.multiplier,
                    jnp.abs(d.slack * d.multiplier),
                    jnp.abs(d.equalities),
                    jnp.zeros(1),
                )
            )
        )
        return (
            jnp.where(d.feasible & finite, error, jnp.inf),
            jnp.any(d.slack <= 1e-8),
            d.feasible & finite,
        )

    return jax.vmap(point)(values, states, residual)


class _EGMData(NamedTuple):
    approximation: JaxApproximationData | JaxNodalData
    inverse: jax.Array
    params: jax.Array
    future: jax.Array
    z: jax.Array
    zn: jax.Array
    weights: jax.Array
    targets: jax.Array
    rows: jax.Array
    lower: jax.Array
    upper: jax.Array


def _build_update(
    model: Model,
    adapter: EGMAdapter,
    boundary: str,
    constraint: EGMConstraint | None = None,
):
    model = snapshot_model(model)
    moment, invert = adapter.moments_integrand, adapter.invert
    transition, expectations, optimality = (
        model.transition,
        model.expectations,
        model.optimality,
    )

    @jax.jit
    def update(coefficients, data):
        def line(z, zn, weights, targets):
            def recover(a):
                xn = a[None]
                states = jnp.concatenate(
                    (jnp.broadcast_to(xn, (len(zn), 1)), zn), axis=1
                )
                un = evaluate_jax(data.approximation, coefficients, states)
                integrands = jax.vmap(lambda u, zz: moment(u, xn, z, zz, data.params))(
                    un, zn
                )
                moments = weights @ integrands
                point = invert(xn, z, moments, data.params)
                # The original forward equations remain the correctness oracle.
                actual_xn = transition(point.u, point.x, z, data.params)
                forward = jax.vmap(
                    lambda u, zz: expectations(
                        point.u, point.x, z, u, xn, zz, data.params
                    )
                )(un, zn)
                r = optimality(point.u, point.x, z, weights @ forward, data.params)
                error = jnp.maximum(
                    jnp.max(jnp.abs(actual_xn - xn)), jnp.max(jnp.abs(r))
                )
                finite = (
                    jnp.all(jnp.isfinite(states))
                    & jnp.all(jnp.isfinite(un))
                    & jnp.all(jnp.isfinite(integrands))
                    & jnp.all(jnp.isfinite(moments))
                    & jnp.all(jnp.isfinite(point.x))
                    & jnp.all(jnp.isfinite(point.u))
                    & jnp.all(jnp.isfinite(forward))
                    & jnp.isfinite(error)
                )
                excess = jnp.maximum(
                    jnp.maximum(
                        (data.lower - states)
                        / jnp.where(
                            data.upper > data.lower, data.upper - data.lower, 1.0
                        ),
                        (states - data.upper)
                        / jnp.where(
                            data.upper > data.lower, data.upper - data.lower, 1.0
                        ),
                    ),
                    0,
                )
                return point.x[0], point.u, point.valid & finite, error, jnp.max(excess)

            x, u, valid, errors, continuation_excess = jax.vmap(recover)(data.future)
            regrid = linear_regrid(x, u, targets, boundary=boundary)
            regridded = regrid.values
            handled = jnp.zeros_like(regrid.uncovered)
            if constraint is not None:
                side = jnp.where(targets < x[0], -1, 1)
                branches = jax.vmap(
                    lambda t, side: constraint.boundary(t[None], z, side, data.params)
                )(targets, side)
                if (
                    branches.u.shape != regridded.shape
                    or branches.valid.shape != targets.shape
                    or branches.binding.shape != targets.shape
                ):
                    raise ValueError(
                        "boundary must return all controls and scalar validity/binding per point"
                    )
                handled = (
                    regrid.uncovered
                    & branches.valid
                    & jnp.all(jnp.isfinite(branches.u), axis=1)
                )
                regridded = jnp.where(handled[:, None], branches.u, regridded)
            return (
                regridded,
                jnp.sum(~valid) + ~regrid.valid_grid,
                jnp.max(errors),
                jnp.sum(regrid.uncovered & ~handled),
                regrid.max_extrapolation,
                jnp.max(continuation_excess),
            )

        values, invalid, errors, uncovered, regrid_excess, continuation_excess = (
            jax.vmap(line)(data.z, data.zn, data.weights, data.targets)
        )
        # Restore the approximation's original node order before fixed projection.
        ordered = jnp.zeros((data.rows.size, values.shape[-1]), dtype=values.dtype)
        ordered = ordered.at[data.rows.reshape(-1)].set(
            values.reshape(-1, values.shape[-1])
        )
        return (
            ordered if data.inverse.shape[0] == 0 else data.inverse @ ordered,
            ordered,
            invalid,
            errors,
            uncovered,
            regrid_excess,
            continuation_excess,
        )

    return update


def _solve_egm(
    model: Model,
    *,
    adapter: EGMAdapter,
    spec: EGMSpec | None = None,
    future_grid: ArrayLike,
    approximation: Function | NodalGrid,
    initial_coefficients: ArrayLike | None = None,
    process: ExogenousProcess | MarkovProcess | None = None,
    parameters: Mapping[str, float] | ArrayLike | None = None,
    quadrature_rule: QuadratureRule | None = None,
    constraint: EGMConstraint | None = None,
    one_step: bool = False,
) -> EGMResult:
    """Solve a smooth stationary policy on an explicit tensor Chebyshev target.

    This first adapter path uses solved-model parameters. Economic callbacks
    must return every control and the scalar state in finalized coordinates.
    Numerical failures return the last accepted policy and slice/iteration
    diagnostics. Invalid setup inputs raise before iteration.
    """
    spec = EGMSpec() if spec is None else spec
    if not isinstance(spec, EGMSpec) or not isinstance(adapter, EGMAdapter):
        raise TypeError("spec and adapter must be EGMSpec and EGMAdapter")
    if not jax.config.read("jax_enable_x64"):
        raise ValueError("EGM requires jax_enable_x64=True")
    if not isinstance(approximation, (Function, NodalGrid)):
        raise TypeError("approximation must be a Function or NodalGrid")
    if constraint is not None and (
        not isinstance(constraint, EGMConstraint)
        or not isinstance(approximation, NodalGrid)
    ):
        raise ValueError("constraints require EGMConstraint and NodalGrid")
    solved = bool(getattr(model, "_steady_solved", False))
    dim = validate_nonlinear_model(model, require_steady=initial_coefficients is None)
    if (
        dim.n_x != 1
        or adapter.control_names != dim.control_names
        or adapter.x_names != dim.x_names
        or adapter.z_names != dim.z_names
    ):
        raise ValueError(
            "adapter names must match finalized model state/control order; one endogenous state required"
        )
    if initial_coefficients is None and spec.initialization is None:
        raise ValueError(
            "provide initial_coefficients or a deliberate steady/linear initialization"
        )
    if initial_coefficients is not None and spec.initialization is not None:
        raise ValueError("initial_coefficients conflicts with initialization")
    future = validate_grid(future_grid, "future_grid")
    process = getattr(model, "_nonlinear_process", None) if process is None else process
    resolved: ExogenousProcess | MarkovProcess
    if isinstance(process, MarkovProcess):
        resolved = process
        if resolved.names != dim.z_names:
            raise ValueError("Markov names must match finalized exogenous order")
        if (
            not isinstance(approximation, NodalGrid)
            or approximation.categories is None
            or not np.array_equal(approximation.categories, resolved.states)
        ):
            raise ValueError(
                "Markov policies require a categorical NodalGrid in exact process state order"
            )
        if quadrature_rule is not None or spec.initialization == "linear":
            raise ValueError(
                "Markov processes do not use Gaussian quadrature or linear initialization"
            )
    else:
        if (
            isinstance(approximation, NodalGrid)
            and approximation.categories is not None
        ):
            raise ValueError("categorical policy grids require MarkovProcess")
        resolved = _resolve_exogenous_process(model, dim, process)
    data, inverse, points = prepare_approximation(
        approximation, dim.n_states, approximation.lb, approximation.ub
    )
    if isinstance(resolved, MarkovProcess):
        from .quadrature import deterministic_quadrature

        rule = deterministic_quadrature().as_jax()
    else:
        rule = resolve_quadrature(
            resolved.innovation_impact.shape[1],
            quadrature_rule,
            kind="tensor",
            degree=spec.quadrature_degree,
            level=0,
            max_nodes=spec.quadrature_max_nodes,
        )
    params = (
        jnp.array(np.array(model.steady_components["params"], copy=True))
        if parameters is None and solved
        else pack_parameters(model, parameters)
    )
    setup = NonlinearSetup(
        approximation,
        data,
        inverse,
        points,
        params,
        resolved.as_jax(),
        rule,
        jnp.array(approximation.lb),
        jnp.array(approximation.ub),
        dim.n_controls,
        1,
        dim.n_z,
    )
    if spec.initialization == "linear":
        assert isinstance(resolved, ExogenousProcess)
        model.linearize(
            Phi=np.asarray(resolved.persistence),
            impact_matrix=np.asarray(resolved.innovation_impact),
        )
    coefficients = initial_policy(
        setup, model, spec.initialization or "steady", initial_coefficients
    )
    host = np.asarray(points)
    zs = (
        np.asarray(resolved.states)
        if isinstance(resolved, MarkovProcess)
        else np.unique(host[:, 1:], axis=0)
    )
    xs = np.unique(host[:, 0])
    rows = []
    for z in zs:
        indices = np.flatnonzero(np.all(host[:, 1:] == z, axis=1))
        indices = indices[np.argsort(host[indices, 0])]
        if not np.array_equal(host[indices, 0], xs):
            raise ValueError("initial EGM target must be a full tensor grid")
        rows.append(indices)
    if isinstance(resolved, MarkovProcess):
        zn, weights = jax.vmap(lambda z: markov_conditional(resolved.as_jax(), z))(
            jnp.array(zs)
        )
    else:
        zn = jax.vmap(
            lambda z: next_exogenous_states_jax(resolved.as_jax(), z, rule.nodes)
        )(jnp.array(zs))
        weights = jnp.broadcast_to(rule.weights, (len(zs), len(rule.weights)))
    iteration_data = _EGMData(
        data,
        inverse,
        setup.params,
        jnp.array(future),
        jnp.array(zs),
        zn,
        weights,
        jnp.broadcast_to(jnp.array(xs), (len(zs), len(xs))),
        jnp.array(np.array(rows)),
        setup.domain_lb,
        setup.domain_ub,
    )
    probe_x = jnp.array([future[len(future) // 2]])
    probe_states = jnp.concatenate(
        (jnp.broadcast_to(probe_x, (zn.shape[1], 1)), zn[0]), axis=1
    )
    probe_u = evaluate_jax(data, coefficients, probe_states)
    probe_moments = jax.vmap(
        lambda u, zz: adapter.moments_integrand(
            u, probe_x, jnp.array(zs[0]), zz, setup.params
        )
    )(probe_u, zn[0])
    adapter.validate_point(
        probe_u[0],
        probe_x,
        jnp.array(zs[0]),
        zn[0, 0],
        setup.params,
        integrated_moments=weights[0] @ probe_moments,
    )
    residuals = _build_residuals(model, setup)
    assert (
        residuals.validity is not None
        and residuals.inspect_points is not None
        and residuals.at_points is not None
    )
    update = _build_update(model, adapter, spec.regrid_boundary, constraint)
    continuation = jnp.array(coefficients) if one_step else None
    history = []
    reason: str | None = "iteration_limit"
    converged = False
    if not one_step and (
        not bool(residuals.validity(coefficients))
        or not np.all(np.isfinite(residuals.batched(coefficients)))
    ):
        reason = "nonfinite_initial_policy"
    else:
        for iteration in range(1, spec.max_iterations + 1):
            candidate, values, invalid, errors, uncovered, rg_excess, cont_excess = (
                update(coefficients, iteration_data)
            )
            old_values = evaluate_jax(data, coefficients, points)
            defect = float(
                jnp.max(jnp.abs(values - old_values)) / (1 + jnp.max(jnp.abs(values)))
            )
            candidate = coefficients + spec.damping * (candidate - coefficients)
            residual = (
                residuals.at_points(
                    coefficients, points, controls=evaluate_jax(data, candidate, points)
                )
                if one_step
                else residuals.batched(candidate)
            )
            norm = float(jnp.max(jnp.abs(residual)))
            binding_nodes, kkt_error = 0, None
            feasible = True
            if constraint is not None:
                kkt, binding, feasible_mask = _constraint_errors(
                    constraint,
                    evaluate_jax(data, candidate, points),
                    points,
                    residual,
                    setup.params,
                )
                norm = float(jnp.max(kkt))
                kkt_error, binding_nodes = norm, int(jnp.sum(binding))
                feasible = bool(jnp.all(feasible_mask))
            history.append(
                EGMIteration(
                    iteration,
                    defect,
                    norm,
                    float(jnp.max(errors)),
                    int(jnp.sum(invalid)),
                    int(jnp.sum(uncovered)),
                    float(jnp.max(rg_excess)),
                    float(jnp.max(cont_excess)),
                    binding_nodes,
                    kkt_error,
                )
            )
            failing = np.flatnonzero(np.asarray(invalid) > 0)
            if len(failing):
                reason = f"invalid_inverse_or_grid: slice={failing[0]}, iteration={iteration}"
                break
            if float(jnp.max(errors)) > spec.inverse_tolerance:
                reason = f"inverse_identity_failed: slice={int(jnp.argmax(errors))}, iteration={iteration}"
                break
            if spec.regrid_boundary == "error" and int(jnp.sum(uncovered)):
                reason = f"uncovered_targets: slice={int(jnp.argmax(uncovered))}, iteration={iteration}"
                break
            diagnostics = (
                residuals.inspect_points(
                    coefficients, points, controls=evaluate_jax(data, candidate, points)
                )
                if one_step
                else residuals.inspect_points(candidate, points)
            )
            if spec.continuation_extrapolation == "error" and (
                float(jnp.max(cont_excess)) > 1e-12 or int(diagnostics[1])
            ):
                reason = f"continuation_outside_domain: iteration={iteration}"
                break
            if not feasible:
                reason = f"infeasible_constraint: iteration={iteration}"
                break
            if (
                not np.all(np.isfinite(candidate))
                or not np.isfinite(norm)
                or int(diagnostics[3])
            ):
                reason = f"nonfinite_iterate: iteration={iteration}"
                break
            coefficients = candidate
            if spec.verbose:
                print(
                    f"egm {iteration}: residual={norm:.6g}, policy_defect={defect:.6g}"
                )
            if norm <= spec.tolerance and (one_step or defect <= spec.tolerance):
                converged, reason = True, None
                break
            if one_step:
                reason = "projection_residual_above_tolerance"
                break
    return EGMResult(
        approximation,
        np.asarray(coefficients),
        spec,
        converged,
        reason,
        tuple(history),
        host,
        future,
        dim.control_names,
        dim.state_names,
        model.label,
        residuals,
        constraint=constraint,
        continuation_coefficients=(
            None if continuation is None else np.asarray(continuation)
        ),
    )


def solve_egm(
    model: Model,
    *,
    adapter: EGMAdapter,
    spec: EGMSpec | None = None,
    future_grid: ArrayLike,
    approximation: Function | NodalGrid,
    initial_coefficients: ArrayLike | None = None,
    process: ExogenousProcess | MarkovProcess | None = None,
    quadrature_rule: QuadratureRule | None = None,
    constraint: EGMConstraint | None = None,
    parameters: Mapping[str, float] | ArrayLike | None = None,
) -> EGMResult:
    """Solve a stationary scalar EGM policy with explicit grids and inversion.

    Supply a feasible initial policy or a deliberate steady/linear initializer.
    A finalized model with explicit coefficients and base parameters needs no
    steady state. Nodal coefficients are fixed-node policy values; Chebyshev
    coefficients retain their existing approximation layout.
    """
    return _solve_egm(
        model,
        adapter=adapter,
        spec=spec,
        future_grid=future_grid,
        approximation=approximation,
        initial_coefficients=initial_coefficients,
        process=process,
        quadrature_rule=quadrature_rule,
        constraint=constraint,
        parameters=parameters,
    )
