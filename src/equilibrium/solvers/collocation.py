"""Global Chebyshev collocation with explicit, stateless JAX policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ..approx import (
    Function,
    make_smolyak_chebyshev,
    make_tensor_chebyshev,
)
from ._nonlinear import (
    NonlinearSetup as _CollocationSetup,
)
from ._nonlinear import (
    _build_residuals,
    _Residuals,
    initial_policy,
    prepare_approximation,
    resolve_quadrature,
)
from ._policy import evaluate_policy_jax as evaluate_jax
from .colloc_spec import (
    CollocationSpec,
    _normalize_dimension_integers,
    _resolve_collocation_prerequisites,
)
from .quadrature import (
    ExogenousProcess,
    QuadratureRule,
)

if TYPE_CHECKING:
    from ..model import Model
    from .results import CollocationIteration, CollocationResult


def _prepare_collocation(
    model: Model,
    spec: CollocationSpec,
    *,
    approximation: Function | None = None,
    quadrature_rule: QuadratureRule | None = None,
    process: ExogenousProcess | None = None,
    initial_coefficients: ArrayLike | None = None,
) -> tuple[_CollocationSetup, jax.Array]:
    if not isinstance(spec, CollocationSpec):
        raise TypeError("spec must be a CollocationSpec")
    if not jax.config.read("jax_enable_x64"):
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
        if spec.approximation == "smolyak_chebyshev":
            levels = _normalize_dimension_integers(
                spec.max_levels, dim.n_states, "max_levels", minimum=0
            )
            approximation = make_smolyak_chebyshev(
                dimension=dim.n_states,
                lb=lower,
                ub=upper,
                max_levels=levels,
                max_total_level=spec.max_total_level,
            )
        else:
            points = _normalize_dimension_integers(
                spec.tensor_points, dim.n_states, "tensor_points", minimum=1
            )
            approximation = make_tensor_chebyshev(
                dimension=dim.n_states, lb=lower, ub=upper, n_points=points
            )
    data, inverse, points_array = prepare_approximation(
        approximation, dim.n_states, lower, upper
    )
    n_innovations = pre.process.innovation_impact.shape[1]
    rule = resolve_quadrature(
        n_innovations,
        quadrature_rule,
        kind=spec.quadrature_kind,
        degree=spec.quadrature_degree,
        level=spec.quadrature_level,
        max_nodes=spec.quadrature_max_nodes,
    )
    setup = _CollocationSetup(
        approximation,
        data,
        jnp.asarray(inverse),
        points_array,
        jnp.array(np.array(model.steady_components["params"], copy=True)),
        pre.process.as_jax(),
        rule,
        jnp.array(lower),
        jnp.array(upper),
        dim.n_controls,
        dim.n_x,
        dim.n_z,
    )
    return setup, initial_policy(
        setup, model, spec.initialization, initial_coefficients
    )


@dataclass(frozen=True)
class _StageResult:
    coefficients: jax.Array
    converged: bool
    failure_reason: str | None
    history: tuple[CollocationIteration, ...]
    coefficient_change: float | None = None


def _build_point_solver(
    residuals: _Residuals, setup: _CollocationSetup, spec: CollocationSpec
) -> Callable:
    """Compile masked Newton and independent line searches across all nodes."""
    point = residuals.raw_point
    if point is None:
        raise RuntimeError("point solver requires shared residual data")
    batch = jax.vmap(point, in_axes=(0, 0, None, None))
    jacobians = jax.vmap(jax.jacfwd(point), in_axes=(0, 0, None, None))

    @jax.jit
    def solve(values, coefficients, points, arrays):
        def residual(u):
            return batch(u, points, coefficients, arrays)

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
            jac = jacobians(u, points, coefficients, arrays)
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
        return solve(values, coefficients, setup.points, residuals.data)

    return solve_at_grid


def _norm(residual: jax.Array) -> float:
    return float(jnp.max(jnp.abs(residual)))


def _validation_failure(
    residuals: _Residuals, coefficients: jax.Array, spec: CollocationSpec
) -> str | None:
    if residuals.validity is not None and not bool(residuals.validity(coefficients)):
        return "nonfinite_model_values"
    if spec.extrapolation != "error":
        return None
    maximum, count = residuals.diagnostics(coefficients)
    return "next_state_outside_domain" if int(count) > 0 else None


def _strict_violation(residuals, coefficients, spec) -> bool:
    return _validation_failure(residuals, coefficients, spec) is not None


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
    history: list[CollocationIteration] = []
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
                coefficients,
                False,
                _validation_failure(residuals, candidate, spec),
                tuple(history),
                change,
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

    raw_batched = residuals.raw_batched
    if raw_batched is None:
        raise RuntimeError("stacked Newton requires shared residual data")

    def flat(c, arrays):
        return raw_batched(c.reshape(shape), arrays).ravel()

    jacobian = jax.jit(jax.jacfwd(flat))
    history: list[CollocationIteration] = []
    change = None
    for iteration in range(1, spec.max_newton_iterations + 1):
        vector = coefficients.ravel()
        residual = flat(vector, residuals.data)
        norm = _norm(residual)
        if not bool(jnp.all(jnp.isfinite(residual))):
            return _StageResult(
                coefficients, False, "nonfinite_residual", tuple(history), change
            )
        if norm <= spec.tolerance:
            return _StageResult(coefficients, True, None, tuple(history), change)
        matrix = jacobian(vector, residuals.data)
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
        outside = None
        for backtrack in range(spec.max_backtracks + 1):
            alpha = 0.5**backtrack
            candidate = (vector + alpha * direction).reshape(shape)
            trial_residual = residuals.batched(candidate)
            finite = bool(
                jnp.all(jnp.isfinite(candidate)) & jnp.all(jnp.isfinite(trial_residual))
            )
            if finite and float(jnp.sum(trial_residual**2)) < merit:
                if _strict_violation(residuals, candidate, spec):
                    outside = _validation_failure(residuals, candidate, spec)
                    continue
                accepted = True
                break
        if not accepted:
            history.append(CollocationIteration("newton", iteration, norm, None, None))
            reason = outside if outside else "newton_line_search_failed"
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
        outcome = _StageResult(
            coefficients, False, _validation_failure(residuals, coefficients, spec), ()
        )
    elif _norm(initial) <= spec.tolerance:
        outcome = _StageResult(coefficients, True, None, ())
    else:
        outcome = _solve_stages(setup, residuals, coefficients, spec)
    maximum, count = residuals.diagnostics(outcome.coefficients)
    history = outcome.history
    var_lists = model.var_lists
    if var_lists is None:
        raise RuntimeError("model variable lists are unavailable")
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
        control_names=tuple(var_lists["u"]),
        state_names=tuple(var_lists["x"]) + tuple(model.exog_list),
        _n_x=setup.n_x,
        solution_context=residuals,
        nonfinite_next_states=int(
            residuals.inspect_points(outcome.coefficients, setup.points)[2]
        ),
    )


__all__ = ["solve_collocation"]
