#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified calibration interface for deterministic and linear path/IRF matching.

This module provides a unified API for calibrating model parameters and/or shocks
to specified target outcomes. It supports:
- Deterministic path matching
- Linear IRF matching
- Linear sequence matching
- Just-identified cases (root solving)
- Over-identified cases (minimization)
- Scalar and vector parameter special cases
- Custom solution builders for non-solver workflows (calibrate_custom)
"""

from __future__ import annotations

import copy
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain, product
from math import prod
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)

import numpy as np
import scipy.optimize as opt

from .det_spec import DetSpec
from .linear_spec import LinearSpec
from .results import (
    DeterministicResult,
    IrfResult,
    PathResult,
    SequenceResult,
    SeriesTransform,
)

GridSearch = Union[
    int,
    Mapping[str, Union[int, Sequence[float]]],
    Sequence[Sequence[float]],
    np.ndarray,
]

logger = logging.getLogger(__name__)


@contextmanager
def _suppress_solver_output(enabled: bool):
    if not enabled:
        yield
        return
    loggers = [
        logging.getLogger("equilibrium.solvers.deterministic"),
        logging.getLogger("equilibrium.solvers.linear"),
        logging.getLogger("equilibrium.model.model"),
        logging.getLogger("equilibrium.solvers.newton"),
    ]
    previous_levels = [(lg, lg.level) for lg in loggers]
    try:
        for lg in loggers:
            lg.setLevel(logging.WARNING)
        yield
    finally:
        for lg, level in previous_levels:
            lg.setLevel(level)


@dataclass
class PointTarget:
    """
    Specifies that a variable's value at a specific time should match a target.

    This is suitable for both deterministic path calibration and individual
    points along an IRF.

    Parameters
    ----------
    variable : str
        Name of the variable to target.
    time : int
        Row index of the solution at which to evaluate the variable.
        Deterministic and linear-sequence paths store the initial state in
        row 0, so a shock in regime 0, period 0 first shows up at
        ``time=1``. IRFs start at impact in row 0 unless computed with
        ``drop_initial=False`` (``LinearSpec(drop_initial=False)``), which
        prepends the pre-shock row so ``time=1`` is impact for every solver.
    value : float
        Target value for the variable at the specified time.
    shock : str, optional
        For IRF matching, the name of the shock that generates the IRF.
        If None, applies to deterministic paths.
    weight : float, default 1.0
        Weight for this target in over-identified optimization problems.
        Higher weights give more importance to matching this target.

    Examples
    --------
    >>> # Match output at time 10 to value 1.05
    >>> target = PointTarget(variable="output", time=10, value=1.05)
    >>>
    >>> # Match consumption at time 5 in response to TFP shock with high weight
    >>> target = PointTarget(variable="c", time=5, value=0.98, shock="tfp", weight=2.0)
    """

    variable: str
    time: int
    value: float
    shock: Optional[str] = None
    weight: float = 1.0

    def __post_init__(self):
        """Validate target specification."""
        if self.time < 0:
            raise ValueError(f"time must be non-negative, got {self.time}")
        if self.weight <= 0:
            raise ValueError(f"weight must be positive, got {self.weight}")


@dataclass
class FunctionalTarget:
    """
    Specifies an arbitrary loss function over a solution object.

    This is useful for complex criteria such as weighted sums of deviations,
    matching moments, or advanced features of the solved path/IRF.

    Parameters
    ----------
    func : callable
        Function that takes a solution object (DeterministicResult, IrfResult,
        or SequenceResult) and returns a vector (or scalar) of target errors.
        The function should return 0 for perfect match.
    description : str, optional
        Human-readable description of what this target represents.
    weights : np.ndarray or list, optional
        Weights for vector-valued functional targets in over-identified problems.
        If None, defaults to ones. Should match the length of the vector returned
        by func. For scalar functions, this is treated as a single weight.
    names : list of str, optional
        Label for each element of the returned error vector, used by
        ``CalibrationResult.target_table()`` and ``summary()``.
    target_values : np.ndarray or list, optional
        Target value for each element, if ``func`` returns
        ``model_value - target_value``. Lets summaries report model values
        (``target_value + error``) alongside the targets.

    Examples
    --------
    >>> # Match the average of consumption over periods 0-10
    >>> def avg_consumption_error(result):
    ...     c_idx = result.var_names.index("c")
    ...     avg_c = np.mean(result.UX[:11, c_idx])
    ...     return avg_c - 0.95
    >>> target = FunctionalTarget(
    ...     func=avg_consumption_error,
    ...     description="Average consumption over first 10 periods = 0.95"
    ... )
    >>>
    >>> # Vector target with custom weights
    >>> def multi_moment_error(result):
    ...     return np.array([mean_error, std_error, skew_error])
    >>> target = FunctionalTarget(
    ...     func=multi_moment_error,
    ...     weights=[1.0, 2.0, 0.5],  # Weight std more heavily
    ...     description="Match multiple moments"
    ... )
    """

    func: Callable[
        [Union[PathResult, DeterministicResult, IrfResult, SequenceResult]],
        Union[float, np.ndarray],
    ]
    description: str = ""
    weights: Optional[Union[np.ndarray, list]] = None
    names: Optional[list[str]] = None
    target_values: Optional[Union[np.ndarray, list]] = None

    def __post_init__(self):
        """Validate and convert weights, names and target values."""
        if self.weights is not None:
            self.weights = np.atleast_1d(self.weights)
            if np.any(self.weights <= 0):
                raise ValueError("All weights must be positive")
        if self.names is not None:
            self.names = list(self.names)
        if self.target_values is not None:
            self.target_values = np.atleast_1d(
                np.asarray(self.target_values, dtype=float)
            )
        lengths = {
            name: len(value)
            for name, value in (
                ("weights", self.weights),
                ("names", self.names),
                ("target_values", self.target_values),
            )
            if value is not None
        }
        if len(set(lengths.values())) > 1:
            raise ValueError(f"FunctionalTarget lengths must agree, got {lengths}")


@dataclass
class ModelParam:
    """
    Declares a base-model parameter to calibrate.

    Changing a ``ModelParam`` triggers ``update_copy`` + ``solve_steady`` +
    ``linearize`` (cached: only re-solved when the value actually changes).

    Parameters
    ----------
    name : str
        Key in ``model.params``.
    initial : float
        Starting value for the optimiser.
    bounds : tuple of (float, float)
        (lower, upper) bounds.

    Examples
    --------
    >>> ModelParam("bet", initial=0.95, bounds=(0.90, 0.99))
    """

    name: str
    initial: float
    bounds: tuple[float, float]

    def __post_init__(self):
        if not self.name:
            raise ValueError("ModelParam name must be non-empty")
        lo, hi = self.bounds
        if lo > hi:
            raise ValueError(
                f"ModelParam bounds are inverted: lower ({lo}) > upper ({hi})"
            )
        if not (lo <= self.initial <= hi):
            raise ValueError(
                f"ModelParam initial value {self.initial} is outside "
                f"bounds ({lo}, {hi})"
            )


@dataclass
class ShockParam:
    """
    Declares a shock size to calibrate.

    Changing a ``ShockParam`` only modifies the spec (no model re-solve).

    Parameters
    ----------
    name : str
        Exogenous variable name (must be in ``model.exog_list``).
    initial : float
        Starting value for the optimiser.
    bounds : tuple of (float, float)
        (lower, upper) bounds.
    regime : int
        Regime index in ``DetSpec`` (or ignored for ``LinearSpec``).
    period : int
        Period at which the shock hits (maps to ``shock_per`` in ``DetSpec``).

    Examples
    --------
    >>> ShockParam("Z_til", initial=0.01, bounds=(0.0, 0.1), regime=0, period=0)
    """

    name: str
    initial: float
    bounds: tuple[float, float]
    regime: int = 0
    period: int = 0

    def __post_init__(self):
        if not self.name:
            raise ValueError("ShockParam name must be non-empty")
        if self.regime < 0:
            raise ValueError(
                f"ShockParam regime must be non-negative, got {self.regime}"
            )
        if self.period < 0:
            raise ValueError(
                f"ShockParam period must be non-negative, got {self.period}"
            )
        lo, hi = self.bounds
        if lo > hi:
            raise ValueError(
                f"ShockParam bounds are inverted: lower ({lo}) > upper ({hi})"
            )
        if not (lo <= self.initial <= hi):
            raise ValueError(
                f"ShockParam initial value {self.initial} is outside "
                f"bounds ({lo}, {hi})"
            )


@dataclass
class RegimeParam:
    """
    Declares a regime-specific parameter override to calibrate.

    Changing a ``RegimeParam`` only modifies the spec (no model re-solve).

    Parameters
    ----------
    name : str
        Parameter name to override in ``DetSpec.preset_par_list[regime]``.
    regime : int or list of int
        Regime index (or indices for persistent changes across regimes).
    initial : float
        Starting value for the optimiser.
    bounds : tuple of (float, float)
        (lower, upper) bounds.

    Examples
    --------
    >>> RegimeParam("tau", regime=1, initial=0.35, bounds=(0.2, 0.5))
    >>> RegimeParam("tau", regime=[1, 2, 3], initial=0.35, bounds=(0.2, 0.5))
    """

    name: str
    regime: int | list[int]
    initial: float
    bounds: tuple[float, float]

    def __post_init__(self):
        if not self.name:
            raise ValueError("RegimeParam name must be non-empty")
        # Normalise regime to list
        if isinstance(self.regime, int):
            self.regime = [self.regime]
        for r in self.regime:
            if r < 0:
                raise ValueError(f"RegimeParam regime must be non-negative, got {r}")
        lo, hi = self.bounds
        if lo > hi:
            raise ValueError(
                f"RegimeParam bounds are inverted: lower ({lo}) > upper ({hi})"
            )
        if not (lo <= self.initial <= hi):
            raise ValueError(
                f"RegimeParam initial value {self.initial} is outside "
                f"bounds ({lo}, {hi})"
            )


def calib_param_key(param: Union[ModelParam, ShockParam, RegimeParam]) -> str:
    """
    Name of a calibrated parameter in ``CalibrationResult.parameters``.

    This is also the key in saved calibration files, so it is what
    ``initialize_from_saved`` and ``read_calibrated_params`` see.

    Examples
    --------
    >>> calib_param_key(ModelParam("bet", 0.95, (0.9, 0.99)))
    'bet'
    >>> calib_param_key(ShockParam("Z_til", 0.01, (0.0, 0.1), regime=0, period=2))
    'shock_Z_til_r0_t2'
    >>> calib_param_key(RegimeParam("tau", [1, 2], 0.3, (0.0, 1.0)))
    'regime_tau_r1_2'
    """
    if isinstance(param, ShockParam):
        return f"shock_{param.name}_r{param.regime}_t{param.period}"
    if isinstance(param, RegimeParam):
        return f"regime_{param.name}_r" + "_".join(str(r) for r in param.regime)
    return param.name


@dataclass
class GridSearchResult:
    """Grid diagnostics; arrays use ``CalibrationResult.parameters_array`` order.

    ``best_score`` is the squared residual score before optimization.
    ``evaluations`` includes the baseline and failed attempts; ``failures`` counts
    invalid candidates. The baseline is the original or saved initial guess.
    """

    initial_params: np.ndarray
    best_params: np.ndarray
    best_score: float
    evaluations: int
    failures: int


@dataclass
class CalibrationResult:
    """
    Container for calibration results.

    Attributes
    ----------
    parameters : dict
        Fitted parameter values (parameter name -> value).
    parameters_array : np.ndarray
        Fitted parameter values as array.
    success : bool
        Whether calibration succeeded.
    residual : float
        Final residual norm.
    iterations : int
        Number of iterations or solver-reported function evaluations taken.
        For least squares, excludes numerical-Jacobian evaluations.
    message : str
        Solver message.
    solution : Union[DeterministicResult, IrfResult, SequenceResult]
        The solved path/IRF using the fitted parameters.
    model : object
        The final model instance with fitted parameters.
    grid_search : GridSearchResult | None
        Initial grid diagnostics, or None when grid search was disabled.
    target_details : list of dict, optional
        Per-target evaluation at the fitted parameters (see ``target_table``).
        None if the final solution could not be computed.
    label : str, optional
        Label the parameters were saved under, if any.
    method : str
        Calibration method used ('root_scalar', 'root', 'newton', 'minimize',
        'minimize_scalar', or 'least_squares').
    """

    parameters: Dict[str, float] = field(default_factory=dict)
    parameters_array: np.ndarray = field(default_factory=lambda: np.array([]))
    success: bool = False
    residual: float = np.inf
    iterations: int = 0
    message: str = ""
    solution: Optional[Union[DeterministicResult, IrfResult, SequenceResult]] = None
    model: Optional[Any] = None
    method: str = ""

    grid_search: Optional[GridSearchResult] = None
    target_details: Optional[List[Dict[str, Any]]] = None
    label: Optional[str] = None

    def target_table(self) -> List[Dict[str, Any]]:
        """
        One row per scalar target at the fitted parameters.

        Returns
        -------
        list of dict
            Keys ``target`` (row label), ``model``, ``target_value``,
            ``error`` and ``weight``. ``model`` and ``target_value`` are None
            for functional targets without ``target_values``.
        """
        rows: List[Dict[str, Any]] = []
        for detail in self.target_details or []:
            if detail["type"] == "point":
                rows.append(
                    {
                        "target": f"{detail['variable']}[{detail['time']}]",
                        "model": detail["model_value"],
                        "target_value": detail["target_value"],
                        "error": detail["error"],
                        "weight": detail["weight"],
                    }
                )
                continue
            errors = detail["errors"]
            names = detail.get("names") or [
                f"{detail['description']}[{i}]" for i in range(len(errors))
            ]
            targets = detail.get("target_values")
            for i, error in enumerate(errors):
                target_value = None if targets is None else targets[i]
                rows.append(
                    {
                        "target": names[i],
                        "model": (
                            None if target_value is None else target_value + error
                        ),
                        "target_value": target_value,
                        "error": error,
                        "weight": detail["weights"][i],
                    }
                )
        return rows

    def summary(self) -> str:
        """Human-readable report of the fit: status, parameters and targets."""

        def fmt(value: Optional[float]) -> str:
            return "" if value is None else f"{value:.6g}"

        status = "success" if self.success else "FAILED"
        header = f"Calibration {self.label}" if self.label else "Calibration"
        lines = [
            f"{header}: {status}, residual={self.residual:.3e}, "
            f"iterations={self.iterations}, method={self.method}"
        ]
        if self.message:
            lines.append(f"  message: {self.message}")

        lines.append("Parameters:")
        width = max((len(name) for name in self.parameters), default=0)
        for name, value in self.parameters.items():
            lines.append(f"  {name:<{width}}  {value:.6g}")

        rows = self.target_table()
        if rows:
            lines.append("Targets:")
            width = max(len(row["target"]) for row in rows)
            lines.append(
                f"  {'':<{width}}  {'model':>12}  {'target':>12}  {'error':>12}"
            )
            for row in rows:
                lines.append(
                    f"  {row['target']:<{width}}  {fmt(row['model']):>12}  "
                    f"{fmt(row['target_value']):>12}  {fmt(row['error']):>12}"
                )
        return "\n".join(lines)

    def save(self, label: str, save_dir: Optional[Union[Path, str]] = None) -> Any:
        """
        Save calibrated parameters to disk.

        Parameters
        ----------
        label : str
            Label for the calibration file.
        save_dir : Path | str | None, optional
            Target directory. Defaults to settings.paths.save_dir.

        Returns
        -------
        Path
            Path to the saved file.
        """
        from ..utils.io import save_calibrated_params

        return save_calibrated_params(self.parameters, label, save_dir=save_dir)


# ---------------------------------------------------------------------------
# Internal helpers for declarative calib_params
# ---------------------------------------------------------------------------


def _build_spec(
    template_spec: Union[DetSpec, LinearSpec],
    regime_params: list[RegimeParam],
    shock_params: list[ShockParam],
    regime_vals: np.ndarray,
    shock_vals: np.ndarray,
) -> Union[DetSpec, LinearSpec]:
    """
    Build a concrete spec from a template by applying current regime/shock values.

    For ``DetSpec``: deep-copies, sets regime param overrides, deduplicates
    shocks, then adds calibrated shocks.

    For ``LinearSpec``: creates a new ``LinearSpec`` with the shock size from
    the single ``ShockParam``.
    """
    if isinstance(template_spec, LinearSpec):
        # LinearSpec: at most one ShockParam, no RegimeParam (validated earlier)
        if len(shock_params) == 1:
            return LinearSpec(
                shock_name=shock_params[0].name,
                shock_size=float(shock_vals[0]),
                Nt=template_spec.Nt,
                drop_initial=template_spec.drop_initial,
            )
        # No shock params → return template as-is
        return template_spec

    # DetSpec path
    spec = copy.deepcopy(template_spec)

    # Apply regime param overrides
    for rp, val in zip(regime_params, regime_vals):
        for r in rp.regime:
            spec.update_n_regimes(r + 1)
            spec.preset_par_list[r][rp.name] = float(val)

    # Apply shock params (with deduplication)
    for sp, val in zip(shock_params, shock_vals):
        spec.update_n_regimes(sp.regime + 1)
        # Remove any existing shock matching (name, period) in this regime
        spec.shocks[sp.regime] = [
            s
            for s in spec.shocks[sp.regime]
            if not (s[0] == sp.name and int(s[1]) == sp.period)
        ]
        spec.add_shock(sp.regime, sp.name, shock_per=sp.period, shock_val=float(val))

    return spec


def _build_param_to_model(
    model,
    calib_params: list[Union[ModelParam, ShockParam, RegimeParam]],
    template_spec: Union[DetSpec, LinearSpec],
    suppress_solver_output: bool,
    calibrate_initial: bool,
) -> tuple[Callable, np.ndarray, list[tuple], list[str]]:
    """
    Build an efficient internal ``param_to_model`` callback from declarative
    ``calib_params``.

    Returns
    -------
    param_to_model : callable
        ``(params_array) -> (model, spec)``
    initial_params : np.ndarray
        Concatenated initial values.
    bounds : list of tuple
        Concatenated bounds.
    param_names : list of str
        Human-readable names (same order as array).
    """
    model_params: list[ModelParam] = []
    regime_params: list[RegimeParam] = []
    shock_params: list[ShockParam] = []

    for p in calib_params:
        if isinstance(p, ModelParam):
            model_params.append(p)
        elif isinstance(p, RegimeParam):
            regime_params.append(p)
        elif isinstance(p, ShockParam):
            shock_params.append(p)
        else:
            raise TypeError(f"Unknown calib_param type: {type(p)}")

    if len(calib_params) == 0:
        raise ValueError("calib_params must not be empty")

    # Validate names against model
    for mp in model_params:
        if mp.name not in model.params:
            raise ValueError(
                f"ModelParam name '{mp.name}' not found in model.params. "
                f"Available: {sorted(model.params.keys())}"
            )
    for sp in shock_params:
        if sp.name not in model.exog_list:
            raise ValueError(
                f"ShockParam name '{sp.name}' not found in model.exog_list. "
                f"Available: {model.exog_list}"
            )

    # LinearSpec-specific validation
    if isinstance(template_spec, LinearSpec):
        if len(shock_params) > 1:
            raise ValueError(
                f"LinearSpec supports at most one ShockParam, got {len(shock_params)}"
            )
        if len(regime_params) > 0:
            raise ValueError("LinearSpec does not support RegimeParam")

    # Layout: [model_params..., regime_params..., shock_params...]
    n_mp = len(model_params)
    n_rp = len(regime_params)

    initial = np.array(
        [p.initial for p in model_params]
        + [p.initial for p in regime_params]
        + [p.initial for p in shock_params]
    )
    bounds = (
        [p.bounds for p in model_params]
        + [p.bounds for p in regime_params]
        + [p.bounds for p in shock_params]
    )

    # Build human-readable names
    param_names = [
        calib_param_key(p) for p in chain(model_params, regime_params, shock_params)
    ]

    # Caching closure
    _cache: dict[str, Any] = {
        "model": None,
        "model_param_vals": None,
    }

    # If no model params, solve the base model once
    if n_mp == 0:
        # Solve and linearize once, in the requested calibration mode. A model
        # solved in the other mode is re-solved on a copy, not in place.
        from .deterministic import prepare_base_model

        with _suppress_solver_output(suppress_solver_output):
            _cache["model"] = prepare_base_model(model, calibrate=calibrate_initial)

    def param_to_model(params: np.ndarray) -> tuple:
        params = np.atleast_1d(params)
        mp_vals = params[:n_mp]
        rp_vals = params[n_mp : n_mp + n_rp]
        sp_vals = params[n_mp + n_rp :]

        # --- Model (re)solve ---
        if n_mp > 0:
            cached_vals = _cache["model_param_vals"]
            if cached_vals is None or not np.array_equal(mp_vals, cached_vals):
                param_dict = {mp.name: float(v) for mp, v in zip(model_params, mp_vals)}
                new_model = model.update_copy(params=param_dict)
                with _suppress_solver_output(suppress_solver_output):
                    new_model.solve_steady(calibrate=calibrate_initial, display=False)
                    new_model.linearize()
                _cache["model"] = new_model
                _cache["model_param_vals"] = mp_vals.copy()
            mod = _cache["model"]
        else:
            mod = _cache["model"]

        # --- Spec ---
        spec = _build_spec(template_spec, regime_params, shock_params, rp_vals, sp_vals)

        return mod, spec

    return param_to_model, initial, bounds, param_names


def _build_model_updater(
    model,
    model_params: list[ModelParam],
    suppress_solver_output: bool,
    calibrate_initial: bool,
) -> tuple[Callable, np.ndarray, list[tuple], list[str]]:
    """
    Build a model update callback from a list of ModelParam specs.

    Subset of ``_build_param_to_model`` that handles only ``ModelParam``
    (no spec, no ``RegimeParam``, no ``ShockParam``). Used by
    ``calibrate_custom``.

    Returns
    -------
    model_fn : callable
        ``(params_array) -> Model``
    initial_params : np.ndarray
    bounds : list of tuple
    param_names : list of str
    """
    if len(model_params) == 0:
        raise ValueError("calib_params must not be empty")

    for mp in model_params:
        if mp.name not in model.params:
            raise ValueError(
                f"ModelParam name '{mp.name}' not found in model.params. "
                f"Available: {sorted(model.params.keys())}"
            )

    initial = np.array([p.initial for p in model_params])
    bounds = [p.bounds for p in model_params]
    param_names = [p.name for p in model_params]

    _cache: dict[str, Any] = {"model": None, "param_vals": None}

    def model_fn(params: np.ndarray):
        params = np.atleast_1d(params)
        cached_vals = _cache["param_vals"]
        if cached_vals is None or not np.array_equal(params, cached_vals):
            param_dict = {mp.name: float(v) for mp, v in zip(model_params, params)}
            new_model = model.update_copy(params=param_dict)
            with _suppress_solver_output(suppress_solver_output):
                new_model.solve_steady(calibrate=calibrate_initial, display=False)
                new_model.linearize()
            _cache["model"] = new_model
            _cache["param_vals"] = params.copy()
        return _cache["model"]

    return model_fn, initial, bounds, param_names


# ---------------------------------------------------------------------------
# Shared calibration loop
# ---------------------------------------------------------------------------


def _validate_optimizer_options(
    options: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Copy flat tuning options and protect calibration-owned inputs."""
    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise TypeError("optimizer_options must be a mapping or None")
    reserved = {
        "fun",
        "f",
        "x0",
        "x1",
        "args",
        "kwargs",
        "method",
        "bounds",
        "bracket",
        "options",
    }
    conflicts = reserved.intersection(options)
    if conflicts:
        raise ValueError(
            "optimizer_options cannot override calibration inputs or contain "
            f"nested options: {', '.join(sorted(conflicts))}"
        )
    copied = dict(options)
    if "gradient_kwargs" in copied:
        gradients = copied["gradient_kwargs"]
        if gradients is not None and not isinstance(gradients, Mapping):
            raise TypeError(
                "optimizer_options['gradient_kwargs'] must be a mapping or None"
            )
        copied["gradient_kwargs"] = dict(gradients or {})
    return copied


def _prepare_grid(
    grid: GridSearch,
    initial: np.ndarray,
    bounds: list[tuple],
    names: list[str],
    column_order: Optional[list[int]],
) -> tuple[Iterable[tuple[float, ...]], int]:
    """Validate and normalize candidates without materializing Cartesian grids."""
    limits = np.asarray(bounds, dtype=float)
    if limits.shape != (len(initial), 2) or np.any(np.isnan(limits)):
        raise ValueError("grid_search requires one valid bounds pair per parameter")
    if np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError("grid_search bounds must be ordered lower <= upper")

    def axis_values(
        values: Union[int, Sequence[float]], index: int
    ) -> tuple[float, ...]:
        lo, hi = limits[index]
        if isinstance(values, (int, np.integer)) and not isinstance(values, bool):
            if values < 2 or not np.isfinite([lo, hi]).all():
                raise ValueError("Grid counts must be >= 2 and require finite bounds")
            values = np.linspace(lo, hi, int(values))
        else:
            values = np.asarray(values, dtype=float)
        if np.ndim(values) != 1 or len(values) == 0:
            raise ValueError("Grid axes must be nonempty one-dimensional sequences")
        if not np.isfinite(values).all() or np.any(values < lo) or np.any(values > hi):
            raise ValueError("Grid values must be finite and within effective bounds")
        return tuple(dict.fromkeys(float(v) for v in values))

    if isinstance(grid, (int, np.integer)) and not isinstance(grid, bool):
        axes = [axis_values(grid, i) for i in range(len(initial))]
    elif isinstance(grid, Mapping):
        if not grid:
            raise ValueError("grid_search mapping must not be empty")
        for name in grid:
            if names.count(name) != 1:
                raise ValueError(f"Unknown or ambiguous grid parameter name: {name!r}")
        axes = [
            axis_values(grid[name], i) if name in grid else (float(initial[i]),)
            for i, name in enumerate(names)
        ]
    else:
        try:
            rows = np.asarray(grid, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Explicit grid candidates must be a rectangular 2D array"
            ) from exc
        if rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] != len(initial):
            raise ValueError(
                "Explicit grid candidates must have shape (n_candidates, n_params), with n_candidates > 0"
            )
        if column_order is not None:
            rows = rows[:, column_order]
        if (
            not np.isfinite(rows).all()
            or np.any(rows < limits[:, 0])
            or np.any(rows > limits[:, 1])
        ):
            raise ValueError("Grid values must be finite and within effective bounds")
        unique = dict.fromkeys(map(tuple, rows))
        return iter(unique), len(unique)
    return product(*axes), prod(map(len, axes))


def _search_grid(
    candidates: Iterable[tuple[float, ...]],
    count: int,
    initial: np.ndarray,
    bounds: list[tuple],
    evaluate: Callable,
    method: Optional[str],
    progress_every: int,
) -> tuple[GridSearchResult, int]:
    """Compare the baseline and grid using valid residual evaluations only."""
    baseline = np.asarray(initial, dtype=float).copy()
    limits = np.asarray(bounds, dtype=float)
    best = None
    best_score = np.inf
    n_targets = None
    evaluations = failures = 0
    logger.info(
        "Grid search: %d candidates plus the initial guess (if distinct).", count
    )
    for index, row in enumerate(chain([baseline], candidates)):
        params = np.asarray(row, dtype=float)
        if index and np.array_equal(params, baseline):
            continue
        evaluations += 1
        try:
            if (
                not np.isfinite(params).all()
                or np.any(params < limits[:, 0])
                or np.any(params > limits[:, 1])
            ):
                raise ValueError("candidate is nonfinite or outside bounds")
            errors, weights, _ = evaluate(params)
            errors = np.asarray(errors, dtype=float)
            weights = np.asarray(weights, dtype=float)
            if (
                errors.ndim != 1
                or errors.size == 0
                or weights.shape != errors.shape
                or not np.isfinite(errors).all()
                or not np.isfinite(weights).all()
            ):
                raise ValueError("candidate has invalid residuals or weights")
            weighted = len(errors) != len(initial) or (
                method is not None and method.lower() == "nelder-mead"
            )
            with np.errstate(over="ignore", invalid="ignore"):
                score = float(
                    np.sum(errors**2 * weights) if weighted else np.sum(errors**2)
                )
            if not np.isfinite(score):
                raise ValueError("candidate has a nonfinite score")
        except Exception as exc:
            failures += 1
            logger.debug("Grid candidate %d failed: %s", evaluations, exc)
        else:
            if n_targets is None:
                n_targets = len(errors)
            elif len(errors) != n_targets:
                raise ValueError(
                    "Inconsistent target dimensionality across grid candidates"
                )
            if score < best_score:
                best, best_score = params.copy(), score
        if progress_every and evaluations % progress_every == 0:
            logger.info(
                "Grid search eval %d: failures=%d best_score=%g",
                evaluations,
                failures,
                best_score,
            )
    if best is None:
        raise RuntimeError(
            f"Grid search failed: all {evaluations} candidates were invalid"
        )
    assert n_targets is not None
    logger.info("Grid search selected params=%s score=%g", best, best_score)
    return (
        GridSearchResult(baseline, best, best_score, evaluations, failures),
        n_targets,
    )


def _run_calibration_loop(
    solution_fn: Callable,
    initial_params: np.ndarray,
    bounds: list[tuple],
    param_names: list[str],
    targets: list[Union[PointTarget, FunctionalTarget]],
    *,
    series_transforms,
    default_transform,
    method: Optional[str],
    tol: float,
    maxiter: int,
    suppress_solver_output: bool,
    return_solution: bool,
    progress_every: int,
    verbose: bool,
    label: Optional[str],
    save_dir,
    initialize_from_saved: bool,
    load_label: Optional[Union[str, Sequence[str]]],
    gradient_kwargs: Optional[dict] = None,
    optimizer_options: Optional[Mapping[str, Any]] = None,
    grid_search: Optional[GridSearch] = None,
    grid_column_order: Optional[list[int]] = None,
) -> CalibrationResult:
    """
    Run the calibration optimization loop given a solution function.

    Parameters
    ----------
    solution_fn : callable
        ``(params_array) -> (solution, model_or_None)``.  Called at each
        optimizer iteration.  ``solution`` is passed to ``_evaluate_targets``;
        ``model_or_None`` is stored in ``CalibrationResult.model``.
    initial_params : np.ndarray
        Starting parameter values (may be modified by warm-start).
    bounds : list of tuple
        Per-parameter ``(lower, upper)`` bounds.
    param_names : list of str
        Human-readable names matching the parameter array layout.
    targets : list of PointTarget or FunctionalTarget
        Target specifications to match.
    """
    optimizer_options = _validate_optimizer_options(optimizer_options)
    if grid_search is not None:
        initial_params = np.asarray(initial_params, dtype=float).copy()

    # Warm start: override initial values from a previously saved calibration
    if initialize_from_saved:
        load_labels = load_label if load_label is not None else label
        if isinstance(load_labels, str):
            load_labels = [load_labels]
        if not load_labels:
            raise ValueError(
                "initialize_from_saved=True requires either 'label' or 'load_label' "
                "to be set so that saved parameters can be located."
            )
        from ..utils.io import read_calibrated_params

        for candidate in load_labels:
            try:
                saved_params = read_calibrated_params(candidate, save_dir=save_dir)
            except FileNotFoundError:
                continue
            for i, name in enumerate(param_names):
                if name in saved_params:
                    initial_params[i] = saved_params[name]
            logger.info(
                "Warm start: loaded %d/%d parameters from '%s'.",
                sum(n in saved_params for n in param_names),
                len(param_names),
                candidate,
            )
            break
        else:
            logger.warning(
                "initialize_from_saved=True but no saved file found for %s. "
                "Proceeding with original initial values.",
                load_labels,
            )

    n_params = len(initial_params)
    is_scalar = n_params == 1

    def _apply_transforms(solution):
        if series_transforms is None and default_transform is None:
            return solution
        return solution.transform(
            series_transforms=series_transforms,
            default_transform=default_transform,
        )

    def _evaluate_candidate(params):
        solution, _ = solution_fn(params)
        return _evaluate_targets(targets, _apply_transforms(solution))

    # Conservative pre-check before test evaluation
    min_targets = sum(
        1 for t in targets if isinstance(t, (PointTarget, FunctionalTarget))
    )
    if n_params > min_targets and not any(
        isinstance(t, FunctionalTarget) for t in targets
    ):
        raise ValueError(
            f"Problem is under-identified: {n_params} parameters "
            f"but only {min_targets} targets. Add more targets or reduce parameters."
        )

    grid_result = None
    if grid_search is not None:
        if (
            is_scalar
            and method not in ("trf", "secant")
            and (method is None or method.lower() != "nelder-mead")
        ):
            raise ValueError(
                "grid_search requires a scalar method that accepts an initial "
                "guess: use 'trf', 'Nelder-Mead', or 'secant' for a "
                "just-identified problem."
            )
        candidates, count = _prepare_grid(
            grid_search, initial_params, bounds, param_names, grid_column_order
        )
        grid_result, n_targets = _search_grid(
            candidates,
            count,
            initial_params,
            bounds,
            _evaluate_candidate,
            method,
            progress_every,
        )
        initial_params = grid_result.best_params.copy()
        if is_scalar and method == "secant" and n_targets != 1:
            raise ValueError(
                "grid_search with 'secant' requires one target value; use 'trf' or 'Nelder-Mead'."
            )
    else:
        # Preserve dimensionality discovery and fallback when grid search is off.
        try:
            test_errors, _, _ = _evaluate_candidate(initial_params)
            n_targets = len(test_errors)
        except Exception as e:
            logger.warning(
                "Could not determine target dimensionality from test evaluation: "
                "%s. Assuming minimal targets.",
                str(e),
            )
            n_targets = min_targets

    if n_params > n_targets:
        raise ValueError(
            f"Problem is under-identified: {n_params} parameters "
            f"but {n_targets} target values. Add more targets or reduce parameters."
        )

    is_just_identified = n_params == n_targets

    logger.info(
        "Calibration problem: %d params, %d targets, %s, %s",
        n_params,
        n_targets,
        "just-identified" if is_just_identified else "over-identified",
        "scalar" if is_scalar else "vector",
    )

    eval_count = 0

    def _solve_and_evaluate(params, return_weights=False):
        params = np.atleast_1d(params)

        # Enforce bounds before running the solver
        if bounds is not None:
            for val, (lo, hi) in zip(params, bounds):
                if val < lo or val > hi:
                    if return_weights:
                        return np.full(n_targets, 1e10), np.ones(n_targets)
                    else:
                        if is_scalar and n_targets == 1:
                            return 1e10
                        return np.full(n_targets, 1e10)

        try:
            errors, target_weights, details = _evaluate_candidate(params)

            nonlocal eval_count
            eval_count += 1
            if progress_every and eval_count % progress_every == 0:
                params_dict = {
                    name: float(val)
                    for name, val in zip(
                        param_names, np.atleast_1d(params), strict=False
                    )
                }
                residual = np.linalg.norm(errors)
                if return_weights:
                    weighted_errors = target_weights * (np.asarray(errors) ** 2)
                    residual = float(np.sqrt(np.sum(weighted_errors)))
                logger.info(
                    "Calibration eval %d: params=%s residual=%g",
                    eval_count,
                    params_dict,
                    residual,
                )

                if verbose:
                    logger.info("  Target details:")
                    for d in details:
                        if d["type"] == "point":
                            logger.info(
                                "    - %s at t=%d: model=%g, target=%g, error=%g (weight=%g)",
                                d["variable"],
                                d["time"],
                                d["model_value"],
                                d["target_value"],
                                d["error"],
                                d["weight"],
                            )
                        else:  # functional
                            err_str = (
                                f"{d['errors'][0]:g}"
                                if len(d["errors"]) == 1
                                else str([f"{e:g}" for e in d["errors"]])
                            )
                            weight_str = (
                                f"{d['weights'][0]:g}"
                                if len(d["weights"]) == 1
                                else str([f"{w:g}" for w in d["weights"]])
                            )
                            logger.info(
                                "    - %s: error=%s (weight=%s)",
                                d["description"],
                                err_str,
                                weight_str,
                            )

            if return_weights:
                return errors, target_weights
            else:
                if is_scalar and len(errors) == 1:
                    return float(errors[0])
                return errors

        except Exception as e:
            logger.error("Error in objective function: %s", str(e))
            if return_weights:
                return np.full(n_targets, 1e10), np.ones(n_targets)
            else:
                if is_scalar and n_targets == 1:
                    return 1e10
                return np.full(n_targets, 1e10)

    def objective(params):
        return _solve_and_evaluate(params, return_weights=False)

    def objective_with_weights(params):
        return _solve_and_evaluate(params, return_weights=True)

    # Select and run optimization method
    if method == "trf":

        def residual_vector(params: np.ndarray) -> np.ndarray:
            if is_just_identified:
                return np.atleast_1d(np.asarray(objective(params), dtype=float))
            errors, weights = objective_with_weights(params)
            return np.sqrt(weights) * np.asarray(errors, dtype=float)

        result = _solve_least_squares(
            residual_vector, initial_params, bounds, tol, maxiter, optimizer_options
        )
    elif method is not None and method.lower() == "nelder-mead":
        # Nelder-Mead minimizes squared errors even for square systems.
        result = _solve_vector_minimize(
            objective_with_weights,
            initial_params,
            bounds,
            method,
            tol,
            maxiter,
            optimizer_options,
        )
    elif is_just_identified:
        if is_scalar:
            result = _solve_scalar_root(
                objective,
                initial_params[0],
                bounds,
                method,
                tol,
                maxiter,
                optimizer_options,
            )
        else:
            result = _solve_vector_root(
                objective,
                initial_params,
                method,
                tol,
                maxiter,
                gradient_kwargs,
                optimizer_options,
            )
    else:
        if is_scalar:
            result = _solve_scalar_minimize(
                objective_with_weights,
                initial_params[0],
                bounds,
                method,
                tol,
                maxiter,
                optimizer_options,
            )
        else:
            result = _solve_vector_minimize(
                objective_with_weights,
                initial_params,
                bounds,
                method,
                tol,
                maxiter,
                optimizer_options,
            )

    result.grid_search = grid_result

    # Post-process: replace generic param names with descriptive names
    result.parameters = {
        name: float(val) for name, val in zip(param_names, result.parameters_array)
    }

    # Extract final solution
    result.label = label
    try:
        final_solution, final_model = solution_fn(result.parameters_array)
        transformed_solution = _apply_transforms(final_solution)
        if return_solution:
            result.solution = transformed_solution
            result.model = final_model
        else:
            result.solution = None
            result.model = None
        result.target_details = _evaluate_targets(targets, transformed_solution)[2]
    except Exception as e:
        logger.error("Error computing final solution: %s", str(e))
        result.solution = None
        result.model = None

    # Override solver-reported success if residual is not actually small
    if is_just_identified and result.success and result.residual > 10 * tol:
        result.success = False
        result.message = (
            f"Solver reported converged but residual {result.residual:.6g} "
            f"exceeds tolerance {tol:.6g}"
        )

    # Handle automatic saving or error reporting
    if label is not None:
        if result.success:
            result.save(label, save_dir=save_dir)
        else:
            raise RuntimeError(
                f"Calibration failed for label '{label}': {result.message}. "
                "Parameters were not saved."
            )

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def calibrate(
    model,
    targets: List[Union[PointTarget, FunctionalTarget]],
    calib_params: list[Union[ModelParam, ShockParam, RegimeParam]],
    solver: str = "deterministic",
    calibrate_initial: bool = True,
    spec: Union[DetSpec, LinearSpec] = None,
    bounds: Optional[List[tuple]] = None,
    method: Optional[str] = None,
    tol: float = 1e-6,
    maxiter: int = 100,
    suppress_solver_output: bool = True,
    series_transforms: Optional[
        Mapping[str, SeriesTransform | Mapping[str, Any]]
    ] = None,
    default_transform: Optional[SeriesTransform | Mapping[str, Any]] = None,
    return_solution: bool = False,
    progress_every: int = 1,
    verbose: bool = False,
    label: Optional[str] = None,
    save_dir: Optional[Union[Path, str]] = None,
    initialize_from_saved: bool = False,
    load_label: Optional[Union[str, Sequence[str]]] = None,
    gradient_kwargs: Optional[dict] = None,
    optimizer_options: Optional[Mapping[str, Any]] = None,
    grid_search: Optional[GridSearch] = None,
    **solver_kwargs,
) -> CalibrationResult:
    """
    Unified calibration function for fitting parameters to target outcomes.

    Uses declarative parameter specifications (``ModelParam``, ``ShockParam``,
    ``RegimeParam``) to automatically build an efficient internal callback with
    model-level caching. Only ``ModelParam`` changes trigger model re-solving;
    ``ShockParam`` and ``RegimeParam`` changes only modify the spec.

    Parameters
    ----------
    model : Model
        Base model instance to calibrate.
    targets : list of PointTarget or FunctionalTarget
        Target specifications to match.
    calib_params : list of ModelParam, ShockParam, or RegimeParam
        Declarative parameter specifications. Array layout:
        ``[...model_params, ...regime_params, ...shock_params]``.
    solver : str, default "deterministic"
        Solver to use: "deterministic", "linear_irf", or "linear_sequence".
    calibrate_initial : bool, default True
        Whether to apply calibration rules when solving candidate model
        steady states. Also passed to the sequence solvers, so every path in
        the fit starts from a steady state solved in this mode.
    spec : DetSpec or LinearSpec
        Template specification. For deterministic/linear_sequence: ``DetSpec``.
        For linear_irf: ``LinearSpec``. Shock values from ``ShockParam`` and
        regime overrides from ``RegimeParam`` are applied on top of this template.
    bounds : list of tuples, optional
        Parameter bounds. If None, uses bounds from ``calib_params``.
    method : str, optional
        Optimization method. If None, automatically selected based on problem
        structure. Set "trf" for bounded trust-region least squares with a
        numerical Jacobian, for scalar or vector parameters. Target weights
        apply only to over-identified problems, as with existing methods.
    tol : float, default 1e-6
        Convergence tolerance. For "trf", sets ftol, xtol, and gtol.
    maxiter : int, default 100
        Maximum number of iterations. For "trf", sets max_nfev (function
        evaluations excluding numerical-Jacobian evaluations).
    suppress_solver_output : bool, default True
        If True, suppress logging from steady-state, deterministic, and linear
        solvers during calibration evaluations.
    series_transforms : dict[str, SeriesTransform or dict], optional
        Per-series transform specifications keyed by series name or glob
        pattern (e.g. ``"log_*"``; an exact name wins, then the first matching
        pattern). Applied to solution data before evaluating targets. These transforms can include
        log-to-level conversion, deviations from a base period, and first
        differences. The transform base_index refers to the time index in the
        solved path (t=0 is the initial condition).
    default_transform : SeriesTransform or dict, optional
        Transform to apply to any series without an explicit entry in
        series_transforms.
    return_solution : bool, default False
        If True, return the (transformed) solution and model in the result.
    progress_every : int, default 1
        Log calibration progress every N evaluations. Set to 0 to disable.
    verbose : bool, default False
        If True, log detailed information about each target evaluation,
        including model values, target values, and individual errors.
    label : str, optional
        Label for saving results automatically. If provided:
        - On success: saves parameters to disk.
        - On failure: raises RuntimeError.
    save_dir : Path | str, optional
        Directory to save results to when label is provided.
    initialize_from_saved : bool, default False
        If True, load previously saved calibrated parameters and use them as
        initial guesses, overriding the ``initial`` values in ``calib_params``.
        Parameters missing from the saved file retain their original initial
        values. Requires either ``load_label`` or ``label`` to be set.
    load_label : str or sequence of str, optional
        Label to load saved parameters from when ``initialize_from_saved=True``.
        Falls back to ``label`` if not provided. A sequence is tried in order
        and the first label with a saved file is used (e.g. a related fit
        when this one has never been run).
    gradient_kwargs : dict, optional
        Legacy numerical-gradient options for method="newton" only. Prefer
        optimizer_options["gradient_kwargs"]. When both are supplied, their
        entries are merged and optimizer_options takes precedence.
    grid_search : int, mapping, sequence of rows, ndarray, or None
        Optional initial search. An integer >= 2 generates that many evenly
        spaced values per parameter over finite effective bounds. A mapping
        uses result parameter names and supplies counts or explicit 1D axes;
        omitted parameters retain their initial guesses during the search.
        These forms take a Cartesian product. Alternatively, a nonempty 2D
        array or list of tuples supplies exact candidates, with columns in
        caller-supplied calib_params order (all parameters required).
        Values must be finite and within effective bounds. The original or
        saved initial guess is also considered; ties prefer it, then the first
        best candidate. Failed/nonfinite evaluations are skipped; all failing
        raises RuntimeError. Search is sequential and Cartesian cost grows
        multiplicatively. Scalar problems require method='trf', 'Nelder-Mead',
        or 'secant' (one target only). Scores use the optimizer's standard
        squared residual weighting, without backend-specific robust losses.
        Diagnostics are returned in result.grid_search; their arrays follow
        result.parameters_array order (model, regime, then shock parameters).
    optimizer_options : Mapping[str, Any], optional
        Flat, backend-specific tuning options. Passed through SciPy's options
        dictionaries for minimize, minimize_scalar, and root; root_scalar uses
        direct xtol/rtol/maxiter arguments and options for remaining entries.
        For "trf" and the custom Newton solver, passed as keyword arguments.
        Explicit entries override defaults derived from tol and maxiter;
        the final calibration residual check still uses the public tol.
        Use native names, e.g. {"adaptive": True} for Nelder-Mead,
        {"x_scale": "jac", "max_nfev": 500} for TRF, or
        {"max_iterations": 200, "gradient_kwargs": {...}} for Newton.
        Calibration-owned inputs (objective, initial values, method, bounds,
        args/kwargs) and nested "options" are not accepted. Caller mappings
        are not modified. Backend-specific invalid options retain the
        backend's warnings or existing failed-result handling.
    **solver_kwargs
        Additional keyword arguments passed to the model solution solver,
        not the calibration optimizer.

    Returns
    -------
    CalibrationResult
        Result object with fitted parameters, diagnostics, and solution.

    Examples
    --------
    >>> # Calibrate a shock size using linear IRF
    >>> result = calibrate(
    ...     model=base_model,
    ...     targets=[PointTarget(variable="I", time=5, value=0.01)],
    ...     calib_params=[ShockParam("Z_til", initial=0.005, bounds=(0.001, 0.1))],
    ...     solver="linear_irf",
    ...     spec=LinearSpec(shock_name="Z_til", shock_size=0.01, Nt=50),
    ... )

    >>> # Calibrate a model parameter with deterministic solver
    >>> result = calibrate(
    ...     model=base_model,
    ...     targets=[PointTarget(variable="I", time=10, value=0.55)],
    ...     calib_params=[ModelParam("bet", initial=0.95, bounds=(0.90, 0.99))],
    ...     solver="deterministic",
    ...     spec=spec,
    ... )

    >>> # Mixed: model param + shock param
    >>> result = calibrate(
    ...     model=base_model,
    ...     targets=[
    ...         PointTarget(variable="I", time=10, value=0.55),
    ...         PointTarget(variable="I", time=20, value=0.56),
    ...     ],
    ...     calib_params=[
    ...         ModelParam("bet", initial=0.95, bounds=(0.90, 0.99)),
    ...         ShockParam("Z_til", initial=0.01, bounds=(0.0, 0.1)),
    ...     ],
    ...     solver="deterministic",
    ...     spec=spec,
    ... )
    """
    # Validate inputs
    if len(targets) == 0:
        raise ValueError("At least one target must be specified")

    if spec is None:
        raise ValueError("spec is required (DetSpec or LinearSpec)")

    # Validate solver choice
    valid_solvers = ["deterministic", "linear_irf", "linear_sequence"]
    if solver not in valid_solvers:
        raise ValueError(f"Unknown solver: {solver}. Must be one of {valid_solvers}.")

    # Backward compatibility: if provided in solver_kwargs, use it but warn that
    # the explicit calibrate() argument is preferred.
    if "calibrate_initial" in solver_kwargs:
        passed_ci = solver_kwargs.pop("calibrate_initial")
        if passed_ci != calibrate_initial:
            logger.warning(
                "Both calibrate_initial argument (%s) and solver_kwargs['calibrate_initial'] (%s) "
                "were provided; using the explicit calibrate() argument.",
                calibrate_initial,
                passed_ci,
            )
        else:
            logger.info(
                "Received calibrate_initial in solver_kwargs; use calibrate(..., calibrate_initial=...) "
                "instead."
            )

    # Build internal callback from declarative calib_params
    param_to_model, initial_params, auto_bounds, param_names = _build_param_to_model(
        model, calib_params, spec, suppress_solver_output, calibrate_initial
    )

    # Use auto-bounds from calib_params if user didn't pass explicit bounds
    if bounds is None:
        bounds = auto_bounds

    # Build solution_fn: params -> (solution, model)
    def solution_fn(params: np.ndarray):
        mod, spec_from_params = param_to_model(params)

        if isinstance(spec_from_params, DetSpec):
            Nt_local = spec_from_params.Nt
        elif isinstance(spec_from_params, LinearSpec):
            Nt_local = spec_from_params.Nt
        else:
            raise ValueError(
                "spec must be DetSpec or LinearSpec with Nt attribute. "
                f"Got {type(spec_from_params)}"
            )

        with _suppress_solver_output(suppress_solver_output):
            if solver == "deterministic":
                from .deterministic import solve, solve_sequence

                if isinstance(spec_from_params, DetSpec):
                    seq_result = solve_sequence(
                        spec_from_params,
                        mod,
                        Nt_local,
                        tol=solver_kwargs.get("tol", 1e-8),
                        save_results=False,
                        calibrate_initial=calibrate_initial,
                        **{
                            k: v
                            for k, v in solver_kwargs.items()
                            if k not in {"tol", "save_results"}
                        },
                    )
                    sol = (
                        seq_result.splice(Nt_local)
                        if seq_result.n_regimes > 1
                        else seq_result.regimes[0]
                    )
                else:
                    Z_path = np.zeros((Nt_local, len(mod.exog_list)))
                    sol = solve(
                        mod,
                        Z_path,
                        tol=solver_kwargs.get("tol", 1e-8),
                        **{k: v for k, v in solver_kwargs.items() if k != "tol"},
                    )

            elif solver == "linear_irf":
                sol = _compute_irf_from_linear_model(mod, spec_from_params)

            elif solver == "linear_sequence":
                from .linear import solve_sequence_linear

                if not isinstance(spec_from_params, DetSpec):
                    raise ValueError(
                        "linear_sequence solver requires DetSpec specification"
                    )
                seq_result = solve_sequence_linear(
                    spec_from_params,
                    mod,
                    Nt_local,
                    calibrate_initial=calibrate_initial,
                    **{"save_results": False, **solver_kwargs},
                )
                sol = (
                    seq_result.splice(Nt_local)
                    if seq_result.n_regimes > 1
                    else seq_result.regimes[0]
                )

            else:
                raise ValueError(
                    f"Unknown solver: {solver}. Must be 'deterministic', "
                    "'linear_irf', or 'linear_sequence'."
                )

        return sol, mod

    return _run_calibration_loop(
        solution_fn=solution_fn,
        initial_params=initial_params,
        bounds=bounds,
        param_names=param_names,
        targets=targets,
        series_transforms=series_transforms,
        default_transform=default_transform,
        method=method,
        tol=tol,
        maxiter=maxiter,
        suppress_solver_output=suppress_solver_output,
        return_solution=return_solution,
        progress_every=progress_every,
        verbose=verbose,
        label=label,
        save_dir=save_dir,
        initialize_from_saved=initialize_from_saved,
        load_label=load_label,
        gradient_kwargs=gradient_kwargs,
        optimizer_options=optimizer_options,
        grid_search=grid_search,
        grid_column_order=[
            i
            for param_type in (ModelParam, RegimeParam, ShockParam)
            for i, param in enumerate(calib_params)
            if isinstance(param, param_type)
        ],
    )


def calibrate_custom(
    model,
    targets: List[Union[PointTarget, FunctionalTarget]],
    calib_params: list[ModelParam],
    solution_builder: Callable,
    *,
    bounds: Optional[List[tuple]] = None,
    calibrate_initial: bool = True,
    suppress_solver_output: bool = True,
    series_transforms: Optional[
        Mapping[str, SeriesTransform | Mapping[str, Any]]
    ] = None,
    default_transform: Optional[SeriesTransform | Mapping[str, Any]] = None,
    method: Optional[str] = None,
    tol: float = 1e-6,
    maxiter: int = 100,
    return_solution: bool = False,
    progress_every: int = 1,
    verbose: bool = False,
    label: Optional[str] = None,
    save_dir: Optional[Union[Path, str]] = None,
    initialize_from_saved: bool = False,
    load_label: Optional[Union[str, Sequence[str]]] = None,
    gradient_kwargs: Optional[dict] = None,
    optimizer_options: Optional[Mapping[str, Any]] = None,
    grid_search: Optional[GridSearch] = None,
) -> CalibrationResult:
    """
    Calibrate model parameters using a caller-supplied solution builder.

    Provides the same parameter handling, bounds, warm starts, optimizer
    selection, weighting, progress logging, and result packaging as
    ``calibrate()``, but decouples the candidate solution construction from
    the built-in solvers.  This is the right entry point for workflows where
    the target moments are computed by something other than a deterministic or
    linear path solve—for example, a Kalman filter/smoother, a simulated-moments
    estimator, or a custom stochastic simulation.

    Only ``ModelParam`` is supported in ``calib_params``; parameter changes
    trigger ``update_copy`` + ``solve_steady`` + ``linearize`` (with caching).
    For workflows that also need shock or regime parameters, use ``calibrate()``
    with a ``FunctionalTarget`` that runs your custom procedure internally.

    Parameters
    ----------
    model : Model
        Base model instance to calibrate.
    targets : list of PointTarget or FunctionalTarget
        Target specifications to match.  ``PointTarget`` requires that
        ``solution_builder`` returns an object with a ``PathResult``-compatible
        interface (``UX``, ``var_names``, etc.); otherwise a runtime error will
        occur.  ``FunctionalTarget`` works with any return type.
    calib_params : list of ModelParam
        Declarative parameter specifications.  Only ``ModelParam`` is accepted;
        passing ``ShockParam`` or ``RegimeParam`` raises ``TypeError``.
    solution_builder : callable
        ``(model) -> Any``.  Called at each optimizer iteration with the
        candidate model (already solved and linearized).  The return value is
        passed directly to the target evaluation functions.  Use
        ``functools.partial`` or a closure to capture any additional context
        (observed data, configuration, etc.) that the builder needs.
    bounds : list of tuples, optional
        Parameter bounds.  If None, uses bounds from ``calib_params``.
    calibrate_initial : bool, default True
        Whether to apply calibration rules when solving candidate steady states.
    suppress_solver_output : bool, default True
        If True, suppress logging from the steady-state and linearization
        solvers during calibration evaluations.
    series_transforms : dict[str, SeriesTransform or dict], optional
        Per-series transform specifications applied to the solution before
        evaluating targets.
    default_transform : SeriesTransform or dict, optional
        Transform applied to any series without an explicit entry in
        ``series_transforms``.
    method : str, optional
        Optimization method.  If None, automatically selected based on problem
        structure. Set "trf" for bounded trust-region least squares with a
        numerical Jacobian, for scalar or vector parameters. Target weights
        apply only to over-identified problems, as with existing methods.
    tol : float, default 1e-6
        Convergence tolerance. For "trf", sets ftol, xtol, and gtol.
    maxiter : int, default 100
        Maximum number of iterations. For "trf", sets max_nfev (function
        evaluations excluding numerical-Jacobian evaluations).
    return_solution : bool, default False
        If True, return the (transformed) solution and model in the result.
    progress_every : int, default 1
        Log progress every N evaluations.  Set to 0 to disable.
    verbose : bool, default False
        If True, log detailed per-target information at each logged evaluation.
    label : str, optional
        Label for auto-saving results.  On success: saves parameters to disk.
        On failure: raises ``RuntimeError``.
    save_dir : Path | str, optional
        Directory for auto-saved results.
    initialize_from_saved : bool, default False
        If True, load previously saved calibrated parameters as initial guesses.
        Requires ``label`` or ``load_label`` to be set.
    load_label : str or sequence of str, optional
        Label to load saved parameters from.  Falls back to ``label`` if not
        provided. A sequence is tried in order and the first label with a
        saved file is used.
    gradient_kwargs : dict, optional
        Legacy numerical-gradient options for method="newton" only. Prefer
        optimizer_options["gradient_kwargs"]. When both are supplied, their
        entries are merged and optimizer_options takes precedence.
    grid_search : int, mapping, sequence of rows, ndarray, or None
        Optional initial search. An integer >= 2 generates that many evenly
        spaced values per parameter over finite effective bounds. A mapping
        uses result parameter names and supplies counts or explicit 1D axes;
        omitted parameters retain their initial guesses during the search.
        These forms take a Cartesian product. Alternatively, a nonempty 2D
        array or list of tuples supplies exact candidates, with columns in
        caller-supplied calib_params order (all parameters required).
        Values must be finite and within effective bounds. The original or
        saved initial guess is also considered; ties prefer it, then the first
        best candidate. Failed/nonfinite evaluations are skipped; all failing
        raises RuntimeError. Search is sequential and Cartesian cost grows
        multiplicatively. Scalar problems require method='trf', 'Nelder-Mead',
        or 'secant' (one target only). Scores use the optimizer's standard
        squared residual weighting, without backend-specific robust losses.
        Diagnostics are returned in result.grid_search; their arrays follow
        result.parameters_array order (model, regime, then shock parameters).
    optimizer_options : Mapping[str, Any], optional
        Flat, backend-specific tuning options. Passed through SciPy's options
        dictionaries for minimize, minimize_scalar, and root; root_scalar uses
        direct xtol/rtol/maxiter arguments and options for remaining entries.
        For "trf" and the custom Newton solver, passed as keyword arguments.
        Explicit entries override defaults derived from tol and maxiter;
        the final calibration residual check still uses the public tol.
        Use native names, e.g. {"adaptive": True} for Nelder-Mead,
        {"x_scale": "jac", "max_nfev": 500} for TRF, or
        {"max_iterations": 200, "gradient_kwargs": {...}} for Newton.
        Calibration-owned inputs (objective, initial values, method, bounds,
        args/kwargs) and nested "options" are not accepted. Caller mappings
        are not modified. Backend-specific invalid options retain the
        backend's warnings or existing failed-result handling.

    Returns
    -------
    CalibrationResult
        Result object with fitted parameters, diagnostics, and solution.

    Examples
    --------
    >>> import functools
    >>> from equilibrium import calibrate_custom, ModelParam, FunctionalTarget
    >>>
    >>> def run_smoother(model, observed_data):
    ...     smoothed = kalman_smooth(model, observed_data)
    ...     return smoothed
    >>>
    >>> result = calibrate_custom(
    ...     model=base_model,
    ...     targets=[
    ...         FunctionalTarget(
    ...             func=lambda sol: sol.moments - data_moments,
    ...             description="Match regression moments",
    ...         )
    ...     ],
    ...     calib_params=[ModelParam("bet", initial=0.95, bounds=(0.90, 0.99))],
    ...     solution_builder=functools.partial(run_smoother, observed_data=my_data),
    ... )
    """
    if len(targets) == 0:
        raise ValueError("At least one target must be specified")

    if len(calib_params) == 0:
        raise ValueError("calib_params must not be empty")

    for p in calib_params:
        if not isinstance(p, ModelParam):
            raise TypeError(
                f"calibrate_custom only supports ModelParam in calib_params; "
                f"got {type(p).__name__}. "
                f"For ShockParam or RegimeParam, use calibrate()."
            )

    model_fn, initial_params, auto_bounds, param_names = _build_model_updater(
        model, calib_params, suppress_solver_output, calibrate_initial
    )

    if bounds is None:
        bounds = auto_bounds

    def solution_fn(params: np.ndarray):
        mod = model_fn(params)
        sol = solution_builder(mod)
        return sol, mod

    return _run_calibration_loop(
        solution_fn=solution_fn,
        initial_params=initial_params,
        bounds=bounds,
        param_names=param_names,
        targets=targets,
        series_transforms=series_transforms,
        default_transform=default_transform,
        method=method,
        tol=tol,
        maxiter=maxiter,
        suppress_solver_output=suppress_solver_output,
        return_solution=return_solution,
        progress_every=progress_every,
        verbose=verbose,
        label=label,
        save_dir=save_dir,
        initialize_from_saved=initialize_from_saved,
        load_label=load_label,
        gradient_kwargs=gradient_kwargs,
        optimizer_options=optimizer_options,
        grid_search=grid_search,
        grid_column_order=[
            i
            for param_type in (ModelParam, RegimeParam, ShockParam)
            for i, param in enumerate(calib_params)
            if isinstance(param, param_type)
        ],
    )


def _count_targets(targets: List[Union[PointTarget, FunctionalTarget]]) -> int:
    """Count the total number of target values."""
    count = 0
    for target in targets:
        if isinstance(target, PointTarget):
            count += 1
        elif isinstance(target, FunctionalTarget):
            # For functional targets, we need to know dimensionality
            # For now, assume scalar unless we can infer otherwise
            # This will be determined at runtime
            count += 1
        else:
            raise TypeError(f"Unknown target type: {type(target)}")
    return count


def _evaluate_targets(
    targets: List[Union[PointTarget, FunctionalTarget]],
    solution: Union[PathResult, DeterministicResult, IrfResult, SequenceResult],
) -> tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Evaluate all targets against a solution and return errors, weights, and details.

    Returns
    -------
    errors : np.ndarray
        Array of target errors.
    weights : np.ndarray
        Array of target weights (same length as errors).
    details : list of dict
        Detailed information about each target evaluation.
    """
    errors = []
    weights = []
    details = []

    for target in targets:
        if isinstance(target, PointTarget):
            # Extract variable value at specified time
            try:
                var_idx = solution.var_names.index(target.variable)
            except ValueError:
                # Variable not found, check intermediate variables
                if solution.Y is not None and target.variable in solution.y_names:
                    var_idx = solution.y_names.index(target.variable)
                    if target.time >= solution.Y.shape[0]:
                        raise ValueError(
                            f"Time {target.time} out of range for solution "
                            f"with {solution.Y.shape[0]} periods"
                        )
                    actual_value = solution.Y[target.time, var_idx]
                else:
                    raise ValueError(
                        f"Variable '{target.variable}' not found in solution"
                    )
            else:
                if target.time >= solution.UX.shape[0]:
                    raise ValueError(
                        f"Time {target.time} out of range for solution "
                        f"with {solution.UX.shape[0]} periods"
                    )
                actual_value = solution.UX[target.time, var_idx]

            error = actual_value - target.value
            errors.append(error)
            weights.append(target.weight)
            details.append(
                {
                    "type": "point",
                    "variable": target.variable,
                    "time": target.time,
                    "model_value": float(actual_value),
                    "target_value": float(target.value),
                    "error": float(error),
                    "weight": float(target.weight),
                }
            )

        elif isinstance(target, FunctionalTarget):
            # Call user-defined function
            func_result = target.func(solution)
            func_errors = np.atleast_1d(func_result)
            errors.extend(func_errors)

            # Handle weights for functional target
            if target.weights is not None:
                func_weights = np.atleast_1d(target.weights)
                if len(func_weights) != len(func_errors):
                    raise ValueError(
                        f"FunctionalTarget weights length ({len(func_weights)}) "
                        f"must match function output length ({len(func_errors)})"
                    )
                weights.extend(func_weights)
            else:
                # Default to weight of 1.0 for each output
                weights.extend([1.0] * len(func_errors))
                func_weights = np.ones(len(func_errors))

            for attr in ("names", "target_values"):
                value = getattr(target, attr)
                if value is not None and len(value) != len(func_errors):
                    raise ValueError(
                        f"FunctionalTarget {attr} length ({len(value)}) "
                        f"must match function output length ({len(func_errors)})"
                    )
            details.append(
                {
                    "type": "functional",
                    "description": target.description or "FunctionalTarget",
                    "errors": [float(e) for e in func_errors],
                    "weights": [float(w) for w in func_weights],
                    "names": target.names,
                    "target_values": (
                        None
                        if target.target_values is None
                        else [float(v) for v in target.target_values]
                    ),
                }
            )

        else:
            raise TypeError(f"Unknown target type: {type(target)}")

    return np.array(errors), np.array(weights), details


def _compute_irf_from_linear_model(
    model,
    shock_spec: LinearSpec,
) -> IrfResult:
    """
    Compute impulse response function using existing LinearModel machinery.

    This is a thin wrapper around LinearModel.compute_irfs() that extracts
    the IRF for a single shock as specified by LinearSpec.

    Parameters
    ----------
    model : Model
        Model with linearization already computed (model.linear_mod exists).
    shock_spec : LinearSpec
        Shock specification with shock_name, shock_size, and Nt.

    Returns
    -------
    IrfResult
        IRF result container for the specified shock.
    """
    if not isinstance(shock_spec, LinearSpec):
        raise TypeError(
            f"shock_spec must be LinearSpec, got {type(shock_spec).__name__}"
        )

    # Use existing LinearModel.compute_irfs() method
    if not hasattr(model, "linear_mod") or model.linear_mod is None:
        raise ValueError("Model must be linearized before computing IRFs")

    # Compute IRFs for all shocks using existing machinery
    irf_dict = model.linear_mod.compute_irfs(
        shock_spec.Nt, drop_initial=shock_spec.drop_initial
    )

    # Extract the IRF for the requested shock
    if shock_spec.shock_name not in irf_dict:
        raise ValueError(
            f"Shock '{shock_spec.shock_name}' not found. "
            f"Available shocks: {list(irf_dict.keys())}"
        )

    irf_result = irf_dict[shock_spec.shock_name]

    # Scale the IRF by the requested shock size
    # The compute_irfs() method returns unit-sized shocks, so we need to scale
    if shock_spec.shock_size != 1.0:
        irf_result = IrfResult(
            UX=irf_result.UX * shock_spec.shock_size,
            Z=irf_result.Z * shock_spec.shock_size,
            Y=(
                irf_result.Y * shock_spec.shock_size
                if irf_result.Y is not None
                else None
            ),
            UX_ss=irf_result.UX_ss,
            Z_ss=irf_result.Z_ss,
            Y_ss=irf_result.Y_ss,
            model_label=irf_result.model_label,
            var_names=irf_result.var_names,
            exog_names=irf_result.exog_names,
            y_names=irf_result.y_names,
            shock_name=shock_spec.shock_name,
            shock_size=shock_spec.shock_size,
            has_initial=irf_result.has_initial,
        )

    return irf_result


def _solve_least_squares(
    func: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    bounds: Optional[List[tuple]],
    tol: float,
    maxiter: int,
    optimizer_options: Optional[Mapping[str, Any]] = None,
) -> CalibrationResult:
    """Solve a bounded residual problem using trust-region reflective steps."""
    x0 = np.asarray(x0, dtype=float)
    try:
        ls_bounds = (-np.inf, np.inf) if bounds is None else np.asarray(bounds).T
        sol = opt.least_squares(
            func,
            x0,
            method="trf",
            bounds=ls_bounds,
            **{
                "ftol": tol,
                "xtol": tol,
                "gtol": tol,
                "max_nfev": maxiter,
                **(optimizer_options or {}),
            },
        )
        return CalibrationResult(
            parameters={f"param_{i}": float(val) for i, val in enumerate(sol.x)},
            parameters_array=sol.x,
            success=sol.success,
            residual=float(np.linalg.norm(sol.fun)),
            iterations=sol.nfev,
            message=sol.message,
            method="least_squares",
        )
    except Exception as e:
        logger.error("Trust-region least squares failed: %s", str(e))
        return CalibrationResult(
            parameters={f"param_{i}": float(val) for i, val in enumerate(x0)},
            parameters_array=x0,
            success=False,
            message=str(e),
            method="least_squares",
        )


def _solve_scalar_root(
    func: Callable,
    x0: float,
    bounds: Optional[List[tuple]],
    method: Optional[str],
    tol: float,
    maxiter: int,
    optimizer_options: Optional[Mapping[str, Any]] = None,
) -> CalibrationResult:
    """Solve scalar root-finding problem."""
    # Set up bounds
    if bounds is not None and len(bounds) > 0:
        bracket = bounds[0]
    else:
        # Use wide default bracket
        bracket = (x0 - 10.0, x0 + 10.0)

    # Choose method
    if method is None:
        method = "brentq"  # Robust bracketing method

    scalar_options = dict(optimizer_options or {})
    root_kwargs = {"xtol": tol, "maxiter": maxiter}
    for key in ("xtol", "rtol", "maxiter"):
        if key in scalar_options:
            root_kwargs[key] = scalar_options.pop(key)

    def _call_root_scalar(selected_method: str):
        if selected_method == "secant":
            x1 = bracket[1] if x0 != bracket[1] else bracket[0]
            return opt.root_scalar(
                func,
                method=selected_method,
                x0=x0,
                x1=x1,
                **root_kwargs,
                options=scalar_options.copy(),
            )

        return opt.root_scalar(
            func,
            method=selected_method,
            bracket=bracket,
            **root_kwargs,
            options=scalar_options.copy(),
        )

    def _safe_residual(x):
        try:
            return float(abs(func(x)))
        except Exception:
            return np.inf

    try:
        sol = _call_root_scalar(method)

        return CalibrationResult(
            parameters={"param_0": sol.root},
            parameters_array=np.array([sol.root]),
            success=sol.converged,
            residual=_safe_residual(sol.root),
            iterations=sol.iterations if hasattr(sol, "iterations") else 0,
            message=sol.flag if hasattr(sol, "flag") else "",
            method="root_scalar",
        )

    except ValueError as e:
        # Brent-style methods require a sign change; fall back to secant if absent.
        msg = str(e)
        if "different signs" in msg or "sign" in msg:
            try:
                sol = _call_root_scalar("secant")
                return CalibrationResult(
                    parameters={"param_0": sol.root},
                    parameters_array=np.array([sol.root]),
                    success=sol.converged,
                    residual=_safe_residual(sol.root),
                    iterations=sol.iterations if hasattr(sol, "iterations") else 0,
                    message=sol.flag if hasattr(sol, "flag") else msg,
                    method="root_scalar",
                )
            except Exception as secant_err:
                logger.error(
                    "Scalar root finding failed after secant fallback: %s",
                    str(secant_err),
                )
                return CalibrationResult(
                    parameters={"param_0": x0},
                    parameters_array=np.array([x0]),
                    success=False,
                    residual=_safe_residual(x0),
                    message=str(secant_err),
                    method="root_scalar",
                )
        logger.error("Scalar root finding failed: %s", msg)
        return CalibrationResult(
            parameters={"param_0": x0},
            parameters_array=np.array([x0]),
            success=False,
            residual=_safe_residual(x0),
            message=msg,
            method="root_scalar",
        )

    except Exception as e:
        logger.error("Scalar root finding failed: %s", str(e))
        return CalibrationResult(
            parameters={"param_0": x0},
            parameters_array=np.array([x0]),
            success=False,
            residual=_safe_residual(x0),
            message=str(e),
            method="root_scalar",
        )


_ROOT_MAXFEV_METHODS = {"hybr"}


def _solve_vector_root(
    func: Callable,
    x0: np.ndarray,
    method: Optional[str],
    tol: float,
    maxiter: int,
    gradient_kwargs: Optional[dict] = None,
    optimizer_options: Optional[Mapping[str, Any]] = None,
) -> CalibrationResult:
    """Solve vector root-finding problem."""
    if method is None:
        method = "hybr"  # Hybrid Powell method

    if method == "newton":
        from . import newton

        try:
            newton_options = {
                "tol": tol,
                "max_iterations": maxiter,
                "verbose": False,
                **(optimizer_options or {}),
            }
            newton_options["gradient_kwargs"] = {
                **(gradient_kwargs or {}),
                **(newton_options.get("gradient_kwargs") or {}),
            }
            sol = newton.root(
                func,
                x0,
                **newton_options,
            )
            params = {f"param_{i}": val for i, val in enumerate(sol.x)}
            return CalibrationResult(
                parameters=params,
                parameters_array=np.array(sol.x),
                success=sol.success,
                residual=float(sol.dist),
                message="" if sol.success else getattr(sol, "failure_cause", "failed"),
                method="newton",
            )
        except Exception as e:
            logger.error("Newton root finding failed: %s", str(e))
            params = {f"param_{i}": val for i, val in enumerate(x0)}
            return CalibrationResult(
                parameters=params,
                parameters_array=x0,
                success=False,
                message=str(e),
                method="newton",
            )

    # Only hybr uses maxfev; the lm wrapper accepts maxiter.
    iter_key = "maxfev" if method in _ROOT_MAXFEV_METHODS else "maxiter"

    try:
        sol = opt.root(
            func,
            x0,
            method=method,
            tol=tol,
            options={iter_key: maxiter, **(optimizer_options or {})},
        )

        # Build parameter dict
        params = {f"param_{i}": val for i, val in enumerate(sol.x)}

        # Compute residual norm
        residual = np.linalg.norm(sol.fun) if hasattr(sol, "fun") else 0.0

        return CalibrationResult(
            parameters=params,
            parameters_array=sol.x,
            success=sol.success,
            residual=residual,
            iterations=sol.nfev if hasattr(sol, "nfev") else 0,
            message=sol.message,
            method="root",
        )

    except Exception as e:
        logger.error("Vector root finding failed: %s", str(e))
        params = {f"param_{i}": val for i, val in enumerate(x0)}
        return CalibrationResult(
            parameters=params,
            parameters_array=x0,
            success=False,
            message=str(e),
            method="root",
        )


def _solve_scalar_minimize(
    func_with_weights: Callable,
    x0: float,
    bounds: Optional[List[tuple]],
    method: Optional[str],
    tol: float,
    maxiter: int,
    optimizer_options: Optional[Mapping[str, Any]] = None,
) -> CalibrationResult:
    """Solve scalar minimization problem with weighted objectives."""

    # Wrap function to return weighted squared error
    def objective_squared(x):
        errors, weights = func_with_weights(x)
        # Apply weights to squared errors
        weighted_errors = weights * (np.asarray(errors) ** 2)
        return np.sum(weighted_errors)

    # Set up bounds
    if bounds is not None and len(bounds) > 0:
        bracket = bounds[0]
    else:
        bracket = (x0 - 10.0, x0 + 10.0)

    # Choose method
    if method is None:
        method = "bounded"

    try:
        sol = opt.minimize_scalar(
            objective_squared,
            method=method,
            bounds=bracket,
            options={"xatol": tol, "maxiter": maxiter, **(optimizer_options or {})},
        )

        return CalibrationResult(
            parameters={"param_0": sol.x},
            parameters_array=np.array([sol.x]),
            success=sol.success,
            residual=np.sqrt(sol.fun),  # Convert back from weighted squared
            iterations=sol.nfev if hasattr(sol, "nfev") else 0,
            message=sol.message,
            method="minimize_scalar",
        )

    except Exception as e:
        logger.error("Scalar minimization failed: %s", str(e))
        return CalibrationResult(
            parameters={"param_0": x0},
            parameters_array=np.array([x0]),
            success=False,
            message=str(e),
            method="minimize_scalar",
        )


def _solve_vector_minimize(
    func_with_weights: Callable,
    x0: np.ndarray,
    bounds: Optional[List[tuple]],
    method: Optional[str],
    tol: float,
    maxiter: int,
    optimizer_options: Optional[Mapping[str, Any]] = None,
) -> CalibrationResult:
    """Solve vector minimization problem with weighted objectives."""

    # Wrap function to return weighted sum of squared errors
    def objective_squared(x):
        errors, weights = func_with_weights(x)
        # Apply weights to squared errors
        weighted_errors = weights * (np.asarray(errors) ** 2)
        return np.sum(weighted_errors)

    # Choose method
    if method is None:
        method = "L-BFGS-B"

    try:
        sol = opt.minimize(
            objective_squared,
            x0,
            method=method,
            bounds=bounds,
            tol=tol,
            options={"maxiter": maxiter, **(optimizer_options or {})},
        )

        # Build parameter dict
        params = {f"param_{i}": val for i, val in enumerate(sol.x)}

        return CalibrationResult(
            parameters=params,
            parameters_array=sol.x,
            success=sol.success,
            residual=np.sqrt(sol.fun),  # Convert back from weighted squared
            iterations=sol.nfev if hasattr(sol, "nfev") else 0,
            message=sol.message,
            method="minimize",
        )

    except Exception as e:
        logger.error("Vector minimization failed: %s", str(e))
        params = {f"param_{i}": val for i, val in enumerate(x0)}
        return CalibrationResult(
            parameters=params,
            parameters_array=x0,
            success=False,
            message=str(e),
            method="minimize",
        )
