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
    from .results import CollocationResult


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


@dataclass(frozen=True)
class _StageResult:
    coefficients: jax.Array
    converged: bool
    failure_reason: str | None
    history: tuple
    coefficient_change: float | None = None


def _build_point_solver(
    residuals: _Residuals, setup: _CollocationSetup, spec: CollocationSpec
) -> Callable:
    """Compile masked Newton and independent line searches across all nodes."""
    point = getattr(residuals.point, "__wrapped__", residuals.point)
    batch = jax.vmap(point, in_axes=(0, 0, None))
    jacobians = jax.vmap(jax.jacfwd(point), in_axes=(0, 0, None))

    @jax.jit
    def solve(values, coefficients, points):
        def residual(u):
            return batch(u, points, coefficients)

        initial = residual(values)
        finite = jnp.all(jnp.isfinite(initial), axis=1)
        status = jnp.where(finite, 0, 1)  # 1: nonfinite; 2: singular; 3: line search

        def condition(state):
            i, u, r, codes = state
            active = (codes == 0) & (jnp.max(jnp.abs(r), axis=1) > spec.inner_tolerance)
            return (i < spec.max_inner_iterations) & jnp.any(active)

        def step(state):
            i, u, r, codes = state
            active = (codes == 0) & (jnp.max(jnp.abs(r), axis=1) > spec.inner_tolerance)
            jac = jacobians(u, points, coefficients)
            finite_jac = jnp.all(jnp.isfinite(jac), axis=(1, 2))
            safe_jac = jnp.where(active[:, None, None], jac, jnp.eye(setup.n_controls))
            direction = jnp.linalg.solve(safe_jac, -r[..., None])[..., 0]
            finite_step = jnp.all(jnp.isfinite(direction), axis=1)
            valid = active & finite_jac & finite_step
            codes = jnp.where(active & ~finite_jac, 1, codes)
            codes = jnp.where(active & finite_jac & ~finite_step, 2, codes)
            merit = jnp.sum(r**2, axis=1)

            def backtrack(k, line):
                best_u, best_r, accepted = line
                trial = u + (0.5**k) * direction
                trial_r = residual(trial)
                good = (
                    valid
                    & ~accepted
                    & jnp.all(jnp.isfinite(trial), axis=1)
                    & jnp.all(jnp.isfinite(trial_r), axis=1)
                    & (jnp.sum(trial_r**2, axis=1) < merit)
                )
                return (
                    jnp.where(good[:, None], trial, best_u),
                    jnp.where(good[:, None], trial_r, best_r),
                    accepted | good,
                )

            new_u, new_r, accepted = jax.lax.fori_loop(
                0,
                spec.max_backtracks + 1,
                backtrack,
                (u, r, jnp.zeros(u.shape[0], dtype=bool)),
            )
            codes = jnp.where(valid & ~accepted, 3, codes)
            return i + 1, new_u, new_r, codes

        def masked_step(_, state):
            return jax.lax.cond(condition(state), step, lambda state: state, state)

        _, values, final, status = jax.lax.fori_loop(
            0, spec.max_inner_iterations, masked_step, (0, values, initial, status)
        )
        failed = (
            (status != 0)
            | ~jnp.all(jnp.isfinite(final), axis=1)
            | (jnp.max(jnp.abs(final), axis=1) > spec.inner_tolerance)
        )
        return values, failed, status

    def solve_at_grid(values, coefficients):
        return solve(values, coefficients, setup.points)

    return solve_at_grid


def _norm(residual: jax.Array) -> float:
    return float(jnp.max(jnp.abs(residual)))


def _strict_violation(
    residuals: _Residuals, coefficients: jax.Array, spec: CollocationSpec
) -> bool:
    if spec.extrapolation != "error":
        return False
    maximum, count = residuals.diagnostics(coefficients)
    return not bool(jnp.isfinite(maximum)) or int(count) > 0


def _time_iteration(
    setup: _CollocationSetup,
    residuals: _Residuals,
    coefficients: jax.Array,
    spec: CollocationSpec,
    *,
    hybrid: bool = False,
) -> _StageResult:
    from .results import CollocationIteration

    solve_points = _build_point_solver(residuals, setup, spec)
    history = []
    change = None
    limit = spec.hybrid_max_time_iterations if hybrid else spec.max_time_iterations
    for iteration in range(1, limit + 1):
        values = evaluate_jax(setup.approximation_data, coefficients, setup.points)
        values, failed, status = solve_points(values, coefficients)
        failed_count = int(jnp.sum(failed))
        if failed_count:
            history.append(
                CollocationIteration(
                    "time_iteration",
                    iteration,
                    _norm(residuals.batched(coefficients)),
                    None,
                    None,
                    failed_count,
                )
            )
            codes = int(jnp.max(status))
            kind = {
                0: "iteration_limit",
                1: "nonfinite",
                2: "singular_jacobian",
                3: "line_search_failed",
            }[codes]
            return _StageResult(
                coefficients,
                False,
                f"pointwise_{kind}: {failed_count} failed nodes",
                tuple(history),
                change,
            )
        candidate = coefficients + spec.damping * (
            setup.basis_inverse @ values - coefficients
        )
        r = residuals.batched(candidate)
        if not bool(jnp.all(jnp.isfinite(candidate)) & jnp.all(jnp.isfinite(r))):
            return _StageResult(
                coefficients, False, "nonfinite_iterate", tuple(history), change
            )
        if _strict_violation(residuals, candidate, spec):
            return _StageResult(
                coefficients, False, "next_state_outside_domain", tuple(history), change
            )
        change = float(
            jnp.max(jnp.abs(candidate - coefficients))
            / (1 + jnp.max(jnp.abs(candidate)))
        )
        coefficients = candidate
        norm = _norm(r)
        history.append(
            CollocationIteration(
                "time_iteration", iteration, norm, change, spec.damping
            )
        )
        if spec.verbose:
            print(
                f"time_iteration {iteration}: residual={norm:.6g}, change={change:.6g}"
            )
        if norm <= spec.tolerance and change <= spec.tolerance:
            return _StageResult(coefficients, True, None, tuple(history), change)
        if hybrid and change <= spec.hybrid_switch_tolerance:
            return _StageResult(coefficients, False, None, tuple(history), change)
    return _StageResult(
        coefficients,
        False,
        None if hybrid else "time_iteration_limit",
        tuple(history),
        change,
    )


def _validate_newton_size(setup: _CollocationSetup, spec: CollocationSpec) -> None:
    unknowns = setup.basis_inverse.shape[0] * setup.n_controls
    if (
        spec.algorithm != "time_iteration"
        and spec.max_newton_unknowns is not None
        and unknowns > spec.max_newton_unknowns
    ):
        raise ValueError(
            f"stacked Newton has {unknowns} unknowns, exceeding max_newton_unknowns={spec.max_newton_unknowns}; use time_iteration or a smaller grid"
        )


def _stacked_newton(
    setup: _CollocationSetup,
    residuals: _Residuals,
    coefficients: jax.Array,
    spec: CollocationSpec,
) -> _StageResult:
    from .results import CollocationIteration

    _validate_newton_size(setup, spec)
    shape = coefficients.shape

    def flat(c):
        return residuals.batched(c.reshape(shape)).ravel()

    jacobian = jax.jit(jax.jacfwd(flat))
    history = []
    change = None
    for iteration in range(1, spec.max_newton_iterations + 1):
        vector = coefficients.ravel()
        residual = flat(vector)
        norm = _norm(residual)
        if not bool(jnp.all(jnp.isfinite(residual))):
            return _StageResult(
                coefficients, False, "nonfinite_residual", tuple(history), change
            )
        if norm <= spec.tolerance:
            return _StageResult(coefficients, True, None, tuple(history), change)
        matrix = jacobian(vector)
        if not bool(jnp.all(jnp.isfinite(matrix))):
            return _StageResult(
                coefficients, False, "nonfinite_jacobian", tuple(history), change
            )
        direction = jnp.linalg.solve(matrix, -residual)
        if not bool(jnp.all(jnp.isfinite(direction))):
            return _StageResult(
                coefficients, False, "singular_jacobian", tuple(history), change
            )
        merit = float(jnp.sum(residual**2))
        accepted = False
        outside = False
        for backtrack in range(spec.max_backtracks + 1):
            alpha = 0.5**backtrack
            candidate = (vector + alpha * direction).reshape(shape)
            trial_residual = residuals.batched(candidate)
            finite = bool(
                jnp.all(jnp.isfinite(candidate)) & jnp.all(jnp.isfinite(trial_residual))
            )
            if finite and float(jnp.sum(trial_residual**2)) < merit:
                if _strict_violation(residuals, candidate, spec):
                    outside = True
                    continue
                accepted = True
                break
        if not accepted:
            history.append(CollocationIteration("newton", iteration, norm, None, None))
            reason = (
                "next_state_outside_domain" if outside else "newton_line_search_failed"
            )
            return _StageResult(coefficients, False, reason, tuple(history), change)
        change = float(
            jnp.max(jnp.abs(candidate - coefficients))
            / (1 + jnp.max(jnp.abs(candidate)))
        )
        coefficients = candidate
        norm = _norm(trial_residual)
        history.append(CollocationIteration("newton", iteration, norm, change, alpha))
        if spec.verbose:
            print(f"newton {iteration}: residual={norm:.6g}, step={alpha:.6g}")
        if norm <= spec.tolerance:
            return _StageResult(coefficients, True, None, tuple(history), change)
    return _StageResult(
        coefficients, False, "newton_iteration_limit", tuple(history), change
    )


def _solve_stages(
    setup: _CollocationSetup,
    residuals: _Residuals,
    coefficients: jax.Array,
    spec: CollocationSpec,
) -> _StageResult:
    _validate_newton_size(setup, spec)
    if spec.algorithm == "newton":
        return _stacked_newton(setup, residuals, coefficients, spec)
    warm = _time_iteration(
        setup, residuals, coefficients, spec, hybrid=spec.algorithm == "hybrid"
    )
    if (
        spec.algorithm == "time_iteration"
        or warm.converged
        or warm.failure_reason is not None
    ):
        return warm
    final = _stacked_newton(setup, residuals, warm.coefficients, spec)
    return _StageResult(
        final.coefficients,
        final.converged,
        final.failure_reason,
        warm.history + final.history,
        (
            final.coefficient_change
            if final.coefficient_change is not None
            else warm.coefficient_change
        ),
    )


def solve_collocation(
    model: Model,
    spec: CollocationSpec | None = None,
    *,
    approximation: Function | None = None,
    quadrature_rule: QuadratureRule | None = None,
    process: ExogenousProcess | None = None,
    initial_coefficients: ArrayLike | None = None,
) -> CollocationResult:
    """Solve a finalized, steady-solved model on a global Chebyshev grid.

    Numerical failure returns the last accepted finite policy and diagnostics;
    invalid configuration raises before algorithm iteration begins.
    """
    from .results import CollocationResult

    spec = CollocationSpec() if spec is None else spec
    setup, coefficients = _prepare_collocation(
        model,
        spec,
        approximation=approximation,
        quadrature_rule=quadrature_rule,
        process=process,
        initial_coefficients=initial_coefficients,
    )
    _validate_newton_size(setup, spec)
    residuals = _build_residuals(model, setup)
    initial = residuals.batched(coefficients)
    if initial.shape != (setup.points.shape[0], setup.n_controls):
        raise ValueError(
            "model optimality residual must have shape (n_points, n_controls)"
        )
    if not bool(jnp.all(jnp.isfinite(coefficients)) & jnp.all(jnp.isfinite(initial))):
        outcome = _StageResult(coefficients, False, "nonfinite_initial_residual", ())
    elif _strict_violation(residuals, coefficients, spec):
        outcome = _StageResult(coefficients, False, "next_state_outside_domain", ())
    elif _norm(initial) <= spec.tolerance:
        outcome = _StageResult(coefficients, True, None, ())
    else:
        outcome = _solve_stages(setup, residuals, coefficients, spec)
    maximum, count = residuals.diagnostics(outcome.coefficients)
    history = outcome.history
    return CollocationResult(
        policy_function=setup.approximation,
        coefficients=np.asarray(outcome.coefficients),
        spec=spec,
        converged=outcome.converged,
        failure_reason=outcome.failure_reason,
        n_iterations=len(history),
        time_iterations=sum(h.stage == "time_iteration" for h in history),
        newton_iterations=sum(h.stage == "newton" for h in history),
        final_residual=_norm(residuals.batched(outcome.coefficients)),
        final_coefficient_change=outcome.coefficient_change,
        history=history,
        collocation_points=np.asarray(setup.points),
        domain_lb=np.asarray(setup.domain_lb),
        domain_ub=np.asarray(setup.domain_ub),
        max_extrapolation=float(maximum),
        extrapolated_next_states=int(count),
        model_label=model.label,
        control_names=tuple(model.var_lists["u"]),
        state_names=tuple(model.var_lists["x"]) + tuple(model.exog_list),
        _n_x=setup.n_x,
    )


__all__ = ["solve_collocation"]
