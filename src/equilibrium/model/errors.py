"""Exceptions raised by model solution routines."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class SteadyStateError(RuntimeError):
    """Raised when ``Model.solve_steady`` fails after every attempt.

    Subclasses ``RuntimeError`` so existing ``except RuntimeError`` handlers
    keep working. Pass ``raise_on_failure=False`` to ``solve_steady`` to get
    the failed result back instead.

    Attributes
    ----------
    label : str
        Label of the model that failed.
    attempts : list of str
        Initial-guess sources that were tried, in order.
    message : str
        Message from the root finder of the last attempt.
    residual_norm : float or None
        Max-abs residual at the last iterate, if available.
    worst_residuals : list of (str, float)
        Equations with the largest absolute residuals, labeled by the variable
        each one determines (e.g. ``"I (optimality)"``).
    result : object
        The solver result of the last attempt (``Model.res_steady``).
    """

    def __init__(
        self,
        label: str,
        *,
        attempts: Sequence[str] = (),
        message: str = "",
        residual_norm: float | None = None,
        worst_residuals: Sequence[tuple[str, float]] = (),
        result=None,
    ) -> None:
        self.label = label
        self.attempts = list(attempts)
        self.message = message
        self.residual_norm = residual_norm
        self.worst_residuals = list(worst_residuals)
        self.result = result
        super().__init__(self._format())

    def _format(self) -> str:
        lines = [f"Steady-state solve failed for model {self.label!r}."]
        if self.message:
            lines.append(f"  Solver message: {self.message}")
        if self.attempts:
            lines.append(f"  Initial guesses tried: {', '.join(self.attempts)}")
        if self.residual_norm is not None:
            lines.append(f"  Max |residual| at last iterate: {self.residual_norm:.3e}")
        if self.worst_residuals:
            lines.append("  Largest residuals:")
            width = max(len(name) for name, _ in self.worst_residuals)
            for name, value in self.worst_residuals:
                lines.append(f"    {name:<{width}}  {value: .3e}")
        lines.append(
            "  Pass raise_on_failure=False to solve_steady() to inspect "
            "model.res_steady instead."
        )
        return "\n".join(lines)


def summarize_residuals(
    residuals, names: Sequence[str] | None, n_worst: int = 5
) -> tuple[float | None, list[tuple[str, float]]]:
    """Return (max-abs residual, the ``n_worst`` largest named residuals)."""
    if residuals is None:
        return None, []
    values = np.asarray(residuals, dtype=float).ravel()
    if values.size == 0:
        return None, []
    finite = np.where(np.isfinite(values), np.abs(values), np.inf)
    norm = float(np.max(finite))
    if names is None or len(names) != values.size:
        names = [f"residual[{i}]" for i in range(values.size)]
    order = np.argsort(-finite)[:n_worst]
    return norm, [(names[i], float(values[i])) for i in order]
