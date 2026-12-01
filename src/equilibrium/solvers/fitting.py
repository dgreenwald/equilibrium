"""
Declarative fit specifications and a runner on top of ``calibrate``.

A :class:`FitSpec` bundles everything that defines a fit (experiment,
horizons per solver, parameters, targets, optimizer options) and validates it
when constructed. :func:`run_fit` turns a spec into a ``calibrate`` (or
``calibrate_custom``) call for one model and solver, saves the fitted
parameters under :func:`fit_label`, and prints a summary.

Custom objectives plug in as ``FunctionalTarget``s; custom solution
pipelines (e.g. a Kalman smoother) plug in through
``run_fit(solution_builder=...)``.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from ..modspec import ModSpec
from .calibration import (
    CalibrationResult,
    FunctionalTarget,
    ModelParam,
    PointTarget,
    RegimeParam,
    ShockParam,
    calib_param_key,
    calibrate,
    calibrate_custom,
)
from .det_spec import DetSpec
from .linear_spec import LinearSpec
from .results import SeriesTransform

SEQUENCE_SOLVERS = ("deterministic", "linear_sequence")
SOLVERS = (*SEQUENCE_SOLVERS, "linear_irf")
CUSTOM_SOLVER = "custom"

CalibParam = Union[ModelParam, ShockParam, RegimeParam]
Target = Union[PointTarget, FunctionalTarget]

# Arguments that run_fit sets itself and that therefore cannot appear in
# FitSpec.options.
_RUN_FIT_OWNED = frozenset(
    {
        "model",
        "targets",
        "calib_params",
        "solver",
        "spec",
        "label",
        "solution_builder",
        "series_transforms",
        "solver_kwargs",
    }
)
_CALIBRATE_OPTIONS = frozenset(inspect.signature(calibrate).parameters) - (
    _RUN_FIT_OWNED
)
_CUSTOM_OPTIONS = frozenset(inspect.signature(calibrate_custom).parameters) - (
    _RUN_FIT_OWNED
)


def fit_label(model_label: str, fit_name: str, solver: str) -> str:
    """
    Label under which ``run_fit`` saves fitted parameters.

    Read them back with ``read_calibrated_params(fit_label(...))``.

    Examples
    --------
    >>> fit_label("baseline", "tfp_fit", "deterministic")
    'baseline_tfp_fit_deterministic'
    """
    return f"{model_label}_{fit_name}_{solver}"


@dataclass
class FitSpec:
    """
    Declarative specification of a parameter fit.

    Parameters
    ----------
    name : str
        Name of the fit; part of the save label (see :func:`fit_label`).
    experiment : str, list of str, ModSpec, DetSpec or LinearSpec
        Experiment to simulate. Feature names are turned into a spec by the
        ``build_spec`` callback passed to :func:`run_fit`; a ``DetSpec`` or
        ``LinearSpec`` is used directly (copied, with ``Nt`` set per solver).
    Nt : dict
        Horizon per solver. Keys are the solvers this fit may run with:
        ``"deterministic"``, ``"linear_sequence"``, ``"linear_irf"``, or
        ``"custom"`` (for ``run_fit(solution_builder=...)``).
    params : list of ModelParam, ShockParam or RegimeParam
        Parameters to fit. Their result names (``calib_param_key``: the
        parameter name for ``ModelParam``, ``shock_<name>_r<regime>_t<period>``
        for ``ShockParam``) must be unique.
    targets : list of PointTarget or FunctionalTarget
        Targets to match. ``FunctionalTarget`` carries project-specific
        objectives; give it ``names`` / ``target_values`` for readable summaries.
    guess_overrides : dict, optional
        ``{model_label: {param_key: initial}}``: per-model starting values,
        e.g. for a model variant whose optimum is far from the default guess.
        Keys are result names (see ``params``).
    series_transforms : dict, optional
        Transforms applied before evaluating targets. Overrides the
        ``series_transforms`` passed to :func:`run_fit`.
    options : dict, optional
        Extra keyword arguments for ``calibrate`` (e.g. ``tol``, ``maxiter``,
        ``method``, ``initialize_from_saved``). Unknown keys raise.
    solver_options : dict, optional
        Keyword arguments passed through ``calibrate`` to the path solver
        (e.g. ``terminal_condition``). Not checked; not allowed with
        ``solution_builder``.
    description : str, optional
        Free-text description.

    Examples
    --------
    >>> FitSpec(
    ...     name="tfp_fit",
    ...     experiment="tfp_shock",
    ...     Nt={"deterministic": 100, "linear_sequence": 40},
    ...     params=[ModelParam("PERS_log_Z_til", 0.95, (0.5, 0.995)),
    ...             ShockParam("log_Z_til", 0.01, (0.0, 0.05))],
    ...     targets=[PointTarget("log_y", 1, 1.2), PointTarget("log_y", 9, 0.6)],
    ...     options={"tol": 1e-8, "maxiter": 50},
    ... )  # doctest: +SKIP
    """

    name: str
    experiment: Union[str, list, ModSpec, DetSpec, LinearSpec]
    Nt: dict[str, int]
    params: list[CalibParam]
    targets: list[Target]
    guess_overrides: dict[str, dict[str, float]] = field(default_factory=dict)
    series_transforms: Optional[Mapping[str, Union[SeriesTransform, Mapping]]] = None
    options: dict[str, Any] = field(default_factory=dict)
    solver_options: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def __post_init__(self):
        self.Nt = dict(self.Nt)
        self.params = list(self.params)
        self.targets = list(self.targets)
        self.options = dict(self.options)
        self.solver_options = dict(self.solver_options)

        problems: list[str] = []
        if not self.name:
            problems.append("name must be non-empty")
        problems += self._check_solvers()
        problems += self._check_params()
        problems += self._check_targets()
        problems += self._check_options()
        if not problems:
            # Override checks rebuild params, so run them on a valid spec only.
            problems += self._check_overrides()
        if problems:
            raise ValueError(
                f"Invalid FitSpec {self.name!r}:\n  - " + "\n  - ".join(problems)
            )

    # -- validation ---------------------------------------------------------

    def _check_solvers(self) -> list[str]:
        problems = []
        if not self.Nt:
            problems.append("Nt must name at least one solver")
        allowed = (*SOLVERS, CUSTOM_SOLVER)
        for solver, Nt in self.Nt.items():
            if solver not in allowed:
                problems.append(f"Nt: unknown solver {solver!r}; use one of {allowed}")
            if not isinstance(Nt, int) or isinstance(Nt, bool) or Nt <= 0:
                problems.append(f"Nt[{solver!r}] must be a positive int, got {Nt!r}")
        if isinstance(self.experiment, LinearSpec):
            bad = set(self.Nt) - {"linear_irf"}
            if bad:
                problems.append(
                    f"a LinearSpec experiment only supports 'linear_irf', "
                    f"not {sorted(bad)}"
                )
        elif "linear_irf" in self.Nt:
            problems.append("solver 'linear_irf' requires a LinearSpec experiment")
        if isinstance(self.experiment, DetSpec) and CUSTOM_SOLVER in self.Nt:
            problems.append("solver 'custom' does not use a DetSpec experiment")
        return problems

    def _check_params(self) -> list[str]:
        problems = []
        if not self.params:
            problems.append("params must not be empty")
        names = []
        for param in self.params:
            if not isinstance(param, (ModelParam, ShockParam, RegimeParam)):
                problems.append(
                    "params must be ModelParam, ShockParam or RegimeParam, "
                    f"got {type(param).__name__}"
                )
            else:
                names.append(calib_param_key(param))
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            problems.append(f"duplicate params: {duplicates}")
        return problems

    def _check_targets(self) -> list[str]:
        problems = []
        if not self.targets:
            problems.append("targets must not be empty")
        for target in self.targets:
            if not isinstance(target, (PointTarget, FunctionalTarget)):
                problems.append(
                    "targets must be PointTarget or FunctionalTarget, "
                    f"got {type(target).__name__}"
                )
                continue
            if not isinstance(target, PointTarget):
                continue
            for solver, Nt in self.Nt.items():
                n_rows = Nt
                if solver == "linear_irf" and isinstance(self.experiment, LinearSpec):
                    n_rows = Nt + (0 if self.experiment.drop_initial else 1)
                if isinstance(Nt, int) and target.time >= n_rows:
                    problems.append(
                        f"PointTarget({target.variable!r}, time={target.time}) "
                        f"is beyond the {solver!r} horizon ({n_rows} rows)"
                    )
        return problems

    def _check_options(self) -> list[str]:
        problems = []
        allowed = _CALIBRATE_OPTIONS | _CUSTOM_OPTIONS
        owned = sorted(set(self.options) & _RUN_FIT_OWNED)
        if owned:
            problems.append(f"options set by run_fit cannot be given: {owned}")
        unknown = sorted(set(self.options) - allowed - _RUN_FIT_OWNED)
        if unknown:
            problems.append(
                f"unknown options {unknown}; solver arguments belong in "
                "solver_options"
            )
        return problems

    def _check_overrides(self) -> list[str]:
        problems = []
        names = {calib_param_key(p) for p in self.params}
        for model_label, overrides in self.guess_overrides.items():
            if not isinstance(overrides, Mapping):
                problems.append(f"guess_overrides[{model_label!r}] must be a dict")
                continue
            unknown = sorted(set(overrides) - names)
            if unknown:
                problems.append(
                    f"guess_overrides[{model_label!r}]: unknown params {unknown}"
                )
                continue
            try:
                self.params_for(model_label)
            except ValueError as exc:
                problems.append(f"guess_overrides[{model_label!r}]: {exc}")
        return problems

    # -- helpers ------------------------------------------------------------

    @property
    def solvers(self) -> tuple[str, ...]:
        """Solvers this fit may run with (the keys of ``Nt``)."""
        return tuple(self.Nt)

    def params_for(self, model_label: str) -> list[CalibParam]:
        """Parameters with ``guess_overrides[model_label]`` applied."""
        overrides = self.guess_overrides.get(model_label, {})
        return [
            (
                dataclasses.replace(param, initial=overrides[key])
                if (key := calib_param_key(param)) in overrides
                else param
            )
            for param in self.params
        ]


def _check_against_model(mod, fit: FitSpec) -> None:
    """Raise if the fit refers to parameters or variables ``mod`` lacks."""
    problems = []
    exog = set(getattr(mod, "exog_list", []))
    for param in fit.params:
        if isinstance(param, ShockParam):
            if param.name not in exog:
                problems.append(f"ShockParam {param.name!r} is not a model shock")
        elif param.name not in mod.params:
            problems.append(
                f"{type(param).__name__} {param.name!r} is not a model parameter"
            )
    variables = set(getattr(mod, "all_vars", None) or [])
    if variables:
        for target in fit.targets:
            if isinstance(target, PointTarget) and target.variable not in variables:
                problems.append(
                    f"PointTarget variable {target.variable!r} is not in the model"
                )
    if problems:
        raise ValueError(
            f"FitSpec {fit.name!r} does not match model {mod.label!r}:\n  - "
            + "\n  - ".join(problems)
        )


def _build_spec(
    fit: FitSpec,
    solver: str,
    mod,
    mod_spec,
    build_spec: Optional[Callable],
) -> Union[DetSpec, LinearSpec]:
    Nt = fit.Nt[solver]
    experiment = fit.experiment
    if isinstance(experiment, LinearSpec):
        return dataclasses.replace(experiment, Nt=Nt)
    if isinstance(experiment, DetSpec):
        spec = copy.deepcopy(experiment)
    else:
        if build_spec is None:
            raise ValueError(
                f"FitSpec {fit.name!r} names experiment {experiment!r}; pass "
                "build_spec (e.g. configure_experiment) to turn it into a DetSpec"
            )
        spec = build_spec(
            ModSpec.coerce(experiment),
            mod_spec=mod.label if mod_spec is None else mod_spec,
            mod=mod,
            Nt=Nt,
        )
        if isinstance(spec, tuple):
            spec = spec[0]
        if not isinstance(spec, DetSpec):
            raise TypeError(
                f"build_spec must return a DetSpec, got {type(spec).__name__}"
            )
    spec.Nt = Nt
    return spec


def run_fit(
    mod,
    fit: FitSpec,
    *,
    solver: str,
    build_spec: Optional[Callable] = None,
    mod_spec=None,
    series_transforms: Optional[Mapping] = None,
    solution_builder: Optional[Callable] = None,
    label: Optional[str] = None,
    save_tex: bool = False,
    print_summary: bool = True,
    **overrides,
) -> CalibrationResult:
    """
    Fit ``mod`` according to ``fit`` with one solver and save the result.

    Parameters
    ----------
    mod : Model
        Finalized model. Its label selects ``fit.guess_overrides`` and is
        part of the save label.
    fit : FitSpec
        The fit to run.
    solver : str
        One of ``fit.solvers``: ``"deterministic"``, ``"linear_sequence"``,
        ``"linear_irf"``, or ``"custom"`` (requires ``solution_builder``).
    build_spec : callable, optional
        ``build_spec(experiment, *, mod_spec, mod, Nt)`` returning a ``DetSpec``
        (or a tuple whose first element is one), e.g. a project's
        ``configure_experiment``. Required when ``fit.experiment`` is a
        feature name rather than a spec.
    mod_spec : optional
        Passed to ``build_spec``; defaults to ``mod.label``.
    series_transforms : dict, optional
        Used when ``fit.series_transforms`` is None.
    solution_builder : callable, optional
        ``solution_builder(candidate_model) -> PathResult``. Routes the fit
        through ``calibrate_custom`` instead of the built-in solvers (only
        ``ModelParam``s allowed). ``solver`` then only names the fit in the
        save label.
    label : str, optional
        Save label; defaults to ``fit_label(mod.label, fit.name, solver)``.
    save_tex : bool, default False
        Also write the fitted parameters as LaTeX macros
        (``save_calibrated_params_to_latex``) on success.
    print_summary : bool, default True
        Print ``result.summary()``.
    **overrides
        Merged over ``fit.options`` (e.g. ``initialize_from_saved=True``).

    Returns
    -------
    CalibrationResult
        With ``solution`` and ``model`` set (``return_solution=True``).

    Raises
    ------
    ValueError
        If the solver is not in ``fit.Nt``, or the fit names parameters or
        variables the model lacks.
    RuntimeError
        If calibration fails (parameters are then not saved).
    """
    if solver not in fit.Nt:
        raise ValueError(
            f"FitSpec {fit.name!r} has no horizon for solver {solver!r}; "
            f"available: {list(fit.Nt)}"
        )
    if solution_builder is None and solver == CUSTOM_SOLVER:
        raise ValueError("solver 'custom' requires solution_builder")

    _check_against_model(mod, fit)

    if label is None:
        label = fit_label(mod.label, fit.name, solver)
    options = {**fit.options, **overrides}
    transforms = (
        fit.series_transforms
        if fit.series_transforms is not None
        else series_transforms
    )
    params = fit.params_for(mod.label)
    print(f"\nFitting {label} ...")

    if solution_builder is not None:
        bad = [type(p).__name__ for p in params if not isinstance(p, ModelParam)]
        if bad:
            raise TypeError(f"solution_builder fits only support ModelParam, got {bad}")
        if fit.solver_options:
            raise ValueError("solver_options cannot be used with solution_builder")
        unsupported = sorted(set(options) - _CUSTOM_OPTIONS)
        if unsupported:
            raise ValueError(
                f"options not supported with solution_builder: {unsupported}"
            )
        result = calibrate_custom(
            mod,
            fit.targets,
            params,
            solution_builder,
            series_transforms=transforms,
            label=label,
            return_solution=True,
            **options,
        )
    else:
        spec = _build_spec(fit, solver, mod, mod_spec, build_spec)
        result = calibrate(
            mod,
            fit.targets,
            params,
            solver=solver,
            spec=spec,
            series_transforms=transforms,
            label=label,
            return_solution=True,
            **options,
            **fit.solver_options,
        )

    if save_tex and result.success:
        from ..utils.io import save_calibrated_params_to_latex

        save_calibrated_params_to_latex(label, save_dir=options.get("save_dir"))

    if print_summary:
        print(result.summary())
    return result
