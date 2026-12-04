"""Finite-horizon scalar EGM with immutable continuation and parameter snapshots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ..approx import Function
from ..approx.nodal import NodalGrid
from ._nonlinear import pack_parameters, validate_nonlinear_model
from ._policy import PolicyData, prepare_policy
from .egm import EGMResult, _solve_egm
from .egm_spec import EGMAdapter, EGMConstraint, EGMSpec
from .markov import MarkovProcess
from .quadrature import ExogenousProcess, QuadratureRule

if TYPE_CHECKING:
    from ..model import Model


@dataclass(frozen=True)
class EGMLifecycleResult:
    """Chronological policies for solved periods, plus the unchanged terminal policy.

    On failure, periods/policies contain the attempted period and solved suffix;
    earlier periods are not attempted. Every policy retains its own current
    parameter snapshot and the fixed continuation used by its backward step.
    """

    periods: tuple[int, ...]
    policies: tuple[EGMResult, ...]
    terminal_policy: PolicyData
    converged: bool
    failure_period: int | None


def solve_egm_backward(
    model: Model,
    *,
    adapter: EGMAdapter,
    parameters: Sequence[Mapping[str, float] | ArrayLike],
    terminal_coefficients: ArrayLike,
    future_grid: ArrayLike,
    approximation: Function | NodalGrid,
    spec: EGMSpec | None = None,
    process: ExogenousProcess | MarkovProcess | None = None,
    quadrature_rule: QuadratureRule | None = None,
    constraint: EGMConstraint | None = None,
) -> EGMLifecycleResult:
    """Apply one verified EGM update per period, going backward from a terminal policy.

    Period snapshots use the compiled parameter ordering. Derived parameters
    are evaluated by compiled rules. Callbacks and the original expectation
    function use that period's parameter vector; encode any needed future
    parameter values explicitly in that vector. The process and target grid
    stay fixed across periods. Damping and stationary initialization do not
    apply to backward induction and must retain their defaults.
    """
    spec = EGMSpec() if spec is None else spec
    if not isinstance(spec, EGMSpec):
        raise TypeError("spec must be EGMSpec")
    if spec.initialization is not None or spec.damping != 1.0:
        raise ValueError("backward EGM requires initialization=None and damping=1")
    dim = validate_nonlinear_model(model, require_steady=False)
    snapshots = tuple(pack_parameters(model, p) for p in parameters)
    _, _, terminal = prepare_policy(
        approximation,
        terminal_coefficients,
        dim.n_states,
        dim.n_controls,
        approximation.lb,
        approximation.ub,
    )
    continuation = np.array(terminal.coefficients, copy=True)
    policies, periods = [], []
    failure = None
    for period in range(len(snapshots) - 1, -1, -1):
        result = _solve_egm(
            model,
            adapter=adapter,
            spec=spec,
            approximation=approximation,
            future_grid=future_grid,
            initial_coefficients=continuation,
            parameters=snapshots[period],
            process=process,
            quadrature_rule=quadrature_rule,
            constraint=constraint,
            one_step=True,
        )
        policies.append(result)
        periods.append(period)
        if not result.converged:
            failure = period
            break
        continuation = np.array(result.coefficients, copy=True)
    return EGMLifecycleResult(
        tuple(reversed(periods)),
        tuple(reversed(policies)),
        terminal,
        failure is None,
        failure,
    )
