#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run named batches of models and experiments through a list of steps.

A project's ``main.py`` builds a :class:`Runner` from its hooks
(``create_model``, ``configure_model``, ``configure_experiment``, fits),
defines named :class:`Batch` es, and calls :meth:`Runner.cli`::

    runner = Runner(
        create_model=create_model,
        configure_model=configure_model,
        configure_experiment=configure_experiment,
        fits=FIT_SPECS,
        horizons={"irfs": 20, "deterministic": 100, "linear_sequence": 60},
        step_options={"steady": {"save_tex": True}},
    )

    @runner.batches(default="irfs", main=["baseline"])
    def batches(main):
        return {
            "irfs": Batch(models=[main, main + "labor"], steps=["steady", "irfs"]),
            "deterministic": Batch(
                models=[main], experiments=["tfp_shock"], steps=["steady", "solve"]
            ),
        }

    if __name__ == "__main__":
        report = runner.cli()

Steps
-----
A step is a callable ``step(ctx, **options)``, a built-in step name
(``"steady"``, ``"irfs"``, ``"solve"``, ``"fit"``), a name registered with
:meth:`Runner.step`, or a :class:`Step` binding options to one of these.
Plain steps run once per model; steps decorated with :func:`experiment_step`
run once per experiment, with ``ctx.exper`` set. Steps run in list order.

Options for a step are merged from, lowest priority first: the built-in
defaults, ``Runner(step_options={name: {...}})``, and ``Step(name, **options)``.

Experiments
-----------
Experiments are feature specs (``"tfp_shock"``, ``["tfp_path", "news"]``) that
``configure_experiment`` turns into a ``DetSpec``. :class:`Experiment` adds
keyword arguments for ``configure_experiment``:
``Experiment(["replay"], source=main, label="replay_from_main")``.
"""

from __future__ import annotations

import argparse
import functools
import sys
import traceback
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from .modspec import ModSpec
from .run_item import RunItem, SpecInput

__all__ = [
    "Batch",
    "RunContext",
    "RunFailure",
    "RunItem",
    "RunReport",
    "Runner",
    "Step",
    "experiment_step",
    "BUILTIN_STEPS",
    "Experiment",
]

_PER_EXPERIMENT_ATTR = "__equilibrium_per_experiment__"
DEFAULT_SOLVER = "deterministic"


# =============================================================================
# Steps
# =============================================================================


def experiment_step(func: Callable) -> Callable:
    """Mark ``func`` as a step that runs once per experiment.

    Inside the step, ``ctx.exper`` is the experiment's ``ModSpec``. Runs with
    no experiments skip the step.
    """
    setattr(func, _PER_EXPERIMENT_ATTR, True)
    return func


def _is_per_experiment(func: Callable) -> bool:
    while isinstance(func, functools.partial):
        func = func.func
    return bool(getattr(func, _PER_EXPERIMENT_ATTR, False))


def _func_name(func: Callable) -> str:
    while isinstance(func, functools.partial):
        func = func.func
    return getattr(func, "__name__", type(func).__name__)


class Step:
    """A step with bound options.

    Parameters
    ----------
    func : str or callable
        A step name (built-in or registered with :meth:`Runner.step`) or a
        callable ``func(ctx, **options)``.
    **options
        Keyword options passed to the step; they override
        ``Runner(step_options=...)`` for this use only.

    Examples
    --------
    >>> Step("irfs", Nt=8)
    Step('irfs', Nt=8)
    """

    def __init__(self, func: str | Callable, /, **options: Any) -> None:
        if not (isinstance(func, str) or callable(func)):
            raise TypeError(f"Step needs a name or a callable, got {func!r}")
        self.func = func
        self.options = options

    @classmethod
    def coerce(cls, step: "str | Callable | Step") -> "Step":
        return step if isinstance(step, Step) else cls(step)

    @property
    def name(self) -> str:
        return self.func if isinstance(self.func, str) else _func_name(self.func)

    def __repr__(self) -> str:
        args = [repr(self.name)]
        args += [f"{key}={value!r}" for key, value in self.options.items()]
        return f"Step({', '.join(args)})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Step):
            return self.func == other.func and self.options == other.options
        return NotImplemented

    __hash__ = None  # options may be unhashable


# =============================================================================
# Experiments
# =============================================================================


def _freeze(value: Any) -> Any:
    """A hashable stand-in for ``value`` (used only for hashing)."""
    if isinstance(value, Mapping):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(_freeze(v) for v in value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


class Experiment(ModSpec):
    """An experiment spec with extra arguments for ``configure_experiment``.

    The arguments describe *what* the experiment computes, so they change its
    results; give experiments that differ only in arguments distinct labels.
    The runner raises if one model would run two different experiments under
    the same label.

    Parameters
    ----------
    spec : str, list of str, or ModSpec
        Experiment features, as for a plain experiment.
    label : str, optional
        Label for saved results; defaults to the features' label.
    **kwargs
        Passed to ``configure_experiment`` by the ``"solve"`` and ``"fit"``
        steps (and available to custom steps as ``ctx.exper.kwargs``).

    Examples
    --------
    >>> replay = Experiment(["replay", "from_fit"], source=["baseline"])
    >>> replay.label
    'replay_from_fit'
    >>> (replay + "news").kwargs
    {'source': ['baseline']}
    """

    def __init__(
        self, spec: SpecInput = None, /, *, label: str | None = None, **kwargs: Any
    ) -> None:
        super().__init__(spec)
        if isinstance(spec, Experiment):
            kwargs = {**spec.kwargs, **kwargs}
            if label is None and spec.has_custom_label:
                label = spec.label
        self.kwargs = kwargs
        self.has_custom_label = label is not None
        if label is not None:
            self.label = label

    @property
    def feature_label(self) -> str:
        """The features' label, ignoring a custom ``label``."""
        return "_".join(self.features)

    def plus(self, *features: SpecInput) -> "Experiment":
        """Append features; keeps (and merges) arguments, drops a custom label."""
        kwargs = dict(self.kwargs)
        for feature in features:
            if isinstance(feature, Experiment):
                kwargs.update(feature.kwargs)
        return Experiment(ModSpec(self.features).plus(*features), **kwargs)

    def without(self, *features: SpecInput) -> "Experiment":
        """Remove features; keeps arguments, drops a custom label."""
        return Experiment(ModSpec(self.features).without(*features), **self.kwargs)

    def __radd__(self, other: SpecInput) -> "Experiment":
        return Experiment(other).plus(self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Experiment):
            return (
                self.features == other.features
                and self.label == other.label
                and self.kwargs == other.kwargs
            )
        if isinstance(other, ModSpec):
            return (
                not self.kwargs
                and not self.has_custom_label
                and self.features == other.features
            )
        return NotImplemented

    def __hash__(self) -> int:
        if not self.kwargs and not self.has_custom_label:
            return super().__hash__()  # equal to the plain ModSpec
        return hash((tuple(self.features), self.label, _freeze(self.kwargs)))

    def __repr__(self) -> str:
        args = [repr(self.features)]
        if self.has_custom_label:
            args.append(f"label={self.label!r}")
        args += [f"{k}={v!r}" for k, v in self.kwargs.items()]
        return f"Experiment({', '.join(args)})"


def experiment_kwargs(exper: ModSpec | None) -> dict[str, Any]:
    """The ``configure_experiment`` arguments of ``exper`` (``{}`` if plain)."""
    return dict(exper.kwargs) if isinstance(exper, Experiment) else {}


def _describe_experiment(exper: ModSpec) -> str:
    if not isinstance(exper, Experiment) or not exper.kwargs:
        return exper.label
    args = ", ".join(f"{k}={v!r}" for k, v in exper.kwargs.items())
    return f"{exper.label}({args})"


# =============================================================================
# Batches
# =============================================================================


@dataclass(frozen=True, init=False)
class Batch:
    """A named set of runs and the steps to apply to each.

    Parameters
    ----------
    models : sequence
        Model specs (str, list of str, ``ModSpec``) or ``RunItem`` s. Bare
        specs get ``experiments``; a ``RunItem`` keeps its own.
    steps : sequence
        Step names, callables, or :class:`Step` s, run in order.
    experiments : sequence, optional
        Default experiments for bare model specs. Each item is normalized to a
        ``ModSpec``; use a nested list for a multi-feature experiment, and
        :class:`Experiment` to pass arguments to ``configure_experiment``.
    solver : str, optional
        Solver for the ``"solve"`` and ``"fit"`` steps (``ctx.solver``).
        Overridden by ``--solver``; defaults to ``"deterministic"``.
    description : str, optional
        Shown by ``--list``.
    """

    runs: tuple[RunItem, ...]
    steps: tuple[Step, ...]
    experiments: tuple[ModSpec, ...] | None
    solver: str | None
    description: str

    def __init__(
        self,
        models: Iterable[SpecInput | RunItem],
        steps: Iterable[str | Callable | Step],
        *,
        experiments: Iterable[SpecInput] | None = None,
        solver: str | None = None,
        description: str = "",
    ) -> None:
        if isinstance(models, (str, ModSpec, RunItem)):
            raise TypeError("Batch models must be a list, e.g. models=[main]")
        exps = None if experiments is None else _coerce_experiments(experiments)
        runs = tuple(
            m if isinstance(m, RunItem) else RunItem(m, exps or ()) for m in models
        )
        object.__setattr__(self, "runs", runs)
        object.__setattr__(self, "steps", tuple(Step.coerce(s) for s in steps))
        object.__setattr__(self, "experiments", exps)
        object.__setattr__(self, "solver", solver)
        object.__setattr__(self, "description", description)

    def default_experiments(self) -> tuple[ModSpec, ...]:
        """Experiments given to models that replace this batch's (``--model``).

        ``experiments`` if set, otherwise every experiment of the batch's runs
        in first-seen order.
        """
        if self.experiments is not None:
            return self.experiments
        seen: dict[ModSpec, None] = {}
        for run in self.runs:
            seen.update(dict.fromkeys(run.experiments))
        return tuple(seen)


def _coerce_experiments(experiments: Iterable[SpecInput]) -> tuple[ModSpec, ...]:
    if isinstance(experiments, (str, ModSpec)):
        raise TypeError("experiments must be a list, e.g. experiments=['tfp_shock']")
    return tuple(ModSpec.coerce(e) for e in experiments)


# =============================================================================
# Run context and report
# =============================================================================


@dataclass
class RunContext:
    """What a step sees.

    Attributes
    ----------
    runner : Runner
    batch_name : str
    batch : Batch
    args : argparse.Namespace
        Parsed command-line arguments, including ones added with
        :meth:`Runner.add_argument`.
    main : ModSpec
        The main model.
    solver : str
        Solver for this batch (``--solver``, ``Batch.solver``, or
        ``"deterministic"``).
    item : RunItem
        The run being executed.
    mod_spec : ModSpec
        The model spec returned by ``configure_model``.
    mod : Model
        The model built for this run.
    exper : ModSpec or None
        The current experiment (per-experiment steps only).
    results : dict
        Return values of earlier steps of this run: ``results[name]`` for
        per-model steps, ``results[name][exper_label]`` for per-experiment ones.
    """

    runner: "Runner"
    batch_name: str
    batch: Batch
    args: argparse.Namespace
    main: ModSpec
    solver: str
    item: RunItem
    mod_spec: ModSpec
    mod: Any
    exper: ModSpec | None = None
    results: dict[str, Any] = field(default_factory=dict)

    def horizon(self, key: str) -> int:
        """Return ``runner.horizons[key]`` with a helpful error if missing."""
        try:
            return self.runner.horizons[key]
        except KeyError:
            raise KeyError(
                f"No horizon for {key!r}; set Runner(horizons={{{key!r}: ...}}) "
                f"or pass Nt to the step"
            ) from None


@dataclass
class RunFailure:
    """One failed run (with ``continue_on_error``)."""

    label: str
    step: str
    exper: str | None
    error: BaseException

    def __str__(self) -> str:
        where = self.step if self.exper is None else f"{self.step} [{self.exper}]"
        return f"{self.label}: {where}: {type(self.error).__name__}: {self.error}"


@dataclass
class RunReport:
    """Outcome of :meth:`Runner.run`.

    ``contexts`` holds one :class:`RunContext` per run that started (with the
    model and step results) for interactive inspection.
    """

    batch_name: str
    contexts: list[RunContext] = field(default_factory=list)
    failures: list[RunFailure] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def __getitem__(self, label: str) -> RunContext:
        """Return the context of the run whose model label is ``label``."""
        for ctx in self.contexts:
            if ctx.mod_spec.label == label or ctx.item.label == label:
                return ctx
        raise KeyError(label)


# =============================================================================
# Built-in steps
# =============================================================================


def _steady(ctx: RunContext, **options: Any):
    """Solve (and calibrate) the steady state, saving it to the cache."""
    kwargs = {"calibrate": True, "save": True, **options}
    return ctx.mod.solve_steady(**kwargs)


def _irfs(ctx: RunContext, *, Nt: int | None = None, **options: Any):
    """Linearize and compute linear IRFs (``Nt`` defaults to horizons["irfs"])."""
    ctx.mod.linearize()
    Nt = ctx.horizon("irfs") if Nt is None else Nt
    return ctx.mod.compute_linear_irfs(Nt, **options)


@experiment_step
def _solve(ctx: RunContext, *, Nt: int | None = None, **options: Any):
    """Solve the experiment's path with ``ctx.solver``.

    ``"deterministic"`` calls ``deterministic.solve_sequence`` (with
    ``save_regime_steady=True`` by default); ``"linear_sequence"`` calls
    ``linear.solve_sequence_linear``. ``Nt`` defaults to
    ``horizons[ctx.solver]``. A ``y_init`` attribute on the spec is passed
    through unless given as an option.
    """
    from .solvers import deterministic, linear

    if ctx.solver == "deterministic":
        func = deterministic.solve_sequence
        options = {"save_regime_steady": True, **options}
    elif ctx.solver == "linear_sequence":
        func = linear.solve_sequence_linear
    else:
        raise ValueError(
            f"solve step supports solvers 'deterministic' and 'linear_sequence', "
            f"not {ctx.solver!r}"
        )
    det_spec = ctx.runner.build_spec(ctx)
    y_init = getattr(det_spec, "y_init", None)
    if y_init is not None:
        options.setdefault("y_init", y_init)
    Nt = ctx.horizon(ctx.solver) if Nt is None else Nt
    return func(det_spec, ctx.mod, Nt, **options)


@experiment_step
def _fit(ctx: RunContext, **options: Any):
    """Run the ``FitSpec`` named by the experiment with ``equilibrium.run_fit``.

    The experiment's features name the fit; an :class:`Experiment`'s arguments
    go to ``configure_experiment`` when it builds the fit's experiment.
    The fit's horizon comes from ``FitSpec.Nt[ctx.solver]``. Options are
    passed to ``run_fit`` (e.g. ``save_tex=True`` or calibration overrides).
    """
    from .solvers.fitting import run_fit

    runner = ctx.runner
    fit = runner.get_fit(ctx.exper)
    build_spec = None
    if runner.configure_experiment is not None:
        build_spec = functools.partial(
            runner.configure_experiment, **experiment_kwargs(ctx.exper)
        )
    options.setdefault("series_transforms", runner.series_transforms)
    return run_fit(
        ctx.mod,
        fit,
        solver=ctx.solver,
        build_spec=build_spec,
        mod_spec=ctx.mod_spec,
        **options,
    )


BUILTIN_STEPS: dict[str, Callable] = {
    "steady": _steady,
    "irfs": _irfs,
    "solve": _solve,
    "fit": _fit,
}


# =============================================================================
# Runner
# =============================================================================


def _check_experiment_labels(runs: Iterable[RunItem]) -> None:
    seen: dict[tuple[str, str], ModSpec] = {}
    for run in runs:
        for exper in run.experiments:
            key = (run.label, exper.label)
            other = seen.setdefault(key, exper)
            if other != exper:
                raise ValueError(
                    f"Model {run.label!r} has two different experiments labeled "
                    f"{exper.label!r} ({other!r} and {exper!r}); their results "
                    "would overwrite each other. Give one a label=."
                )


@dataclass
class _PlannedStep:
    name: str
    func: Callable
    options: dict[str, Any]
    per_experiment: bool


@dataclass
class _Plan:
    batch_name: str
    batch: Batch
    main: ModSpec
    solver: str
    runs: tuple[RunItem, ...]
    steps: list[_PlannedStep]


class Runner:
    """Build models and run batches of steps for a project.

    Parameters
    ----------
    create_model : callable
        ``create_model(flags, params=..., label=..., fallback_labels=...)``
        returning a finalized ``Model``.
    configure_model : callable, optional
        ``configure_model(mod_spec) -> (flags, params, mod_spec)``. Without
        it, models get no flags or params and keep their spec.
    configure_experiment : callable, optional
        ``configure_experiment(exper, *, mod_spec, mod, **kwargs)`` returning a
        ``DetSpec`` or a tuple whose first element is one. Used by ``"solve"``
        and, for fits that name an experiment, by ``"fit"``. ``kwargs`` are an
        :class:`Experiment`'s arguments.
    fits : mapping, optional
        ``{name: FitSpec}`` used by the ``"fit"`` step.
    init_from : mapping or callable, optional
        Labels whose cached steady states seed a model without its own cache:
        ``{label: [labels]}`` or ``init_from(mod_spec) -> list[str]``.
    fallback_to_main : bool, default True
        Also seed every model from the main model's cache (last).
    horizons : mapping, optional
        Default ``Nt`` per step or solver: keys ``"irfs"``,
        ``"deterministic"``, ``"linear_sequence"``.
    series_transforms : mapping, optional
        Passed to ``run_fit`` by the ``"fit"`` step.
    step_options : mapping, optional
        ``{step_name: {option: value}}`` defaults for every batch.
    description : str, optional
        Command-line help text.
    """

    def __init__(
        self,
        *,
        create_model: Callable,
        configure_model: Callable | None = None,
        configure_experiment: Callable | None = None,
        fits: Mapping[str, Any] | None = None,
        init_from: Mapping[str, Sequence[str]] | Callable | None = None,
        fallback_to_main: bool = True,
        horizons: Mapping[str, int] | None = None,
        series_transforms: Mapping | None = None,
        step_options: Mapping[str, Mapping[str, Any]] | None = None,
        description: str | None = None,
    ) -> None:
        self.create_model = create_model
        self.configure_model = configure_model
        self.configure_experiment = configure_experiment
        self.fits = dict(fits or {})
        self.init_from = init_from
        self.fallback_to_main = fallback_to_main
        self.horizons = dict(horizons or {})
        self.series_transforms = series_transforms
        self.step_options = {k: dict(v) for k, v in (step_options or {}).items()}
        self.description = description

        self._steps: dict[str, Callable] = {}
        self._arguments: list[tuple[tuple, dict]] = []
        self._batches_func: Callable | None = None
        self.default_batch: str | None = None
        self.default_main: ModSpec = ModSpec(None)

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def step(self, func: Callable | None = None, *, name: str | None = None):
        """Register a step so batches can refer to it by name.

        Use as ``@runner.step`` or ``@runner.step(name="...")``; stack with
        ``@experiment_step`` (either order) for a per-experiment step.
        """

        def register(f: Callable) -> Callable:
            key = name or _func_name(f)
            if key in BUILTIN_STEPS:
                raise ValueError(f"{key!r} is a built-in step; choose another name")
            if key in self._steps and self._steps[key] is not f:
                raise ValueError(f"A step named {key!r} is already registered")
            self._steps[key] = f
            return f

        return register(func) if func is not None else register

    def add_argument(self, *args: Any, **kwargs: Any) -> None:
        """Add a project-specific command-line option (``argparse`` syntax).

        Its value is available to steps as ``ctx.args.<dest>``; programmatic
        :meth:`run` calls take it as a keyword argument.
        """
        self._arguments.append((args, kwargs))

    def batches(
        self,
        func: Callable | None = None,
        *,
        default: str | None = None,
        main: SpecInput = None,
    ):
        """Register the function returning ``{name: Batch}`` for a main model.

        Use as a decorator: ``@runner.batches(default="steady", main=[...])``.
        ``default`` is the batch run when none is named; ``main`` the default
        main model passed to the function.
        """

        def register(f: Callable) -> Callable:
            self._batches_func = f
            self.default_batch = default
            self.default_main = ModSpec.coerce(main)
            return f

        return register(func) if func is not None else register

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def get_batches(self, main: SpecInput = None) -> dict[str, Batch]:
        """Return the batches for ``main`` (default: the registered main)."""
        if self._batches_func is None:
            raise RuntimeError(
                "No batches registered; decorate a function with "
                "@runner.batches(...)"
            )
        main = self.default_main if main is None else ModSpec.coerce(main)
        batches = self._batches_func(main)
        for name, batch in batches.items():
            if not isinstance(batch, Batch):
                raise TypeError(
                    f"Batch {name!r} is a {type(batch).__name__}, not Batch"
                )
        return batches

    def resolve_step(self, step: str | Callable | Step) -> _PlannedStep:
        """Resolve a step to its function and merged options."""
        step = Step.coerce(step)
        if isinstance(step.func, str):
            func = self._steps.get(step.func) or BUILTIN_STEPS.get(step.func)
            if func is None:
                known = sorted({*BUILTIN_STEPS, *self._steps})
                raise ValueError(f"Unknown step {step.func!r}; known steps: {known}")
            name = step.func
        else:
            func = step.func
            name = next((k for k, f in self._steps.items() if f is func), step.name)
        options = {**self.step_options.get(name, {}), **step.options}
        return _PlannedStep(name, func, options, _is_per_experiment(func))

    def get_fit(self, exper: SpecInput):
        """Return the ``FitSpec`` named by ``exper``."""
        exper = ModSpec.coerce(exper)
        name = "_".join(exper.features)
        try:
            return self.fits[name]
        except KeyError:
            raise KeyError(
                f"Unknown fit {name!r}; available: {sorted(self.fits)}"
            ) from None

    def build_spec(self, ctx: RunContext):
        """Build the ``DetSpec`` for ``ctx.exper`` with ``configure_experiment``."""
        if self.configure_experiment is None:
            raise RuntimeError("The solve step needs Runner(configure_experiment=...)")
        spec = self.configure_experiment(
            ctx.exper,
            mod_spec=ctx.mod_spec,
            mod=ctx.mod,
            **experiment_kwargs(ctx.exper),
        )
        return spec[0] if isinstance(spec, tuple) else spec

    def fallback_labels(self, mod_spec: ModSpec, main: ModSpec) -> list[str]:
        """Labels whose cached steady states seed ``mod_spec`` (in order)."""
        if callable(self.init_from):
            labels = list(self.init_from(mod_spec))
        else:
            labels = list((self.init_from or {}).get(mod_spec.label, []))
        if self.fallback_to_main and main.label:
            labels.append(main.label)
        return [lab for lab in dict.fromkeys(labels) if lab != mod_spec.label]

    def build_model(self, item: RunItem, main: ModSpec):
        """Configure and create the model for ``item``.

        Returns ``(mod, mod_spec)``.
        """
        if self.configure_model is not None:
            flags, params, mod_spec = self.configure_model(item.mod_spec)
            mod_spec = ModSpec.coerce(mod_spec)
        else:
            flags, params, mod_spec = {}, {}, item.mod_spec
        mod = self.create_model(
            flags,
            params=params,
            label=mod_spec.label,
            fallback_labels=self.fallback_labels(mod_spec, main),
        )
        return mod, mod_spec

    # ------------------------------------------------------------------
    # Planning and execution
    # ------------------------------------------------------------------

    def plan(
        self,
        batch_name: str | None = None,
        *,
        main: SpecInput = None,
        models: Iterable[SpecInput] | None = None,
        experiments: Iterable[SpecInput] | None = None,
        solver: str | None = None,
    ) -> _Plan:
        """Resolve a batch into runs and steps without running anything.

        ``models`` replaces the batch's models (each gets the batch's default
        experiments); ``experiments`` replaces every run's experiments.
        Raises if the batch or a step name is unknown, a ``"fit"`` step
        names a fit that does not exist, or one model would run two different
        experiments under the same label (their results would overwrite).
        """
        main = self.default_main if main is None else ModSpec.coerce(main)
        batch_name = batch_name or self.default_batch
        batches = self.get_batches(main)
        if batch_name is None:
            raise ValueError(
                f"No batch given and no default; choose from {list(batches)}"
            )
        try:
            batch = batches[batch_name]
        except KeyError:
            raise KeyError(
                f"Unknown batch {batch_name!r}; choose from {list(batches)}"
            ) from None

        if models is not None:
            default_exps = batch.default_experiments()
            runs = tuple(RunItem(m, default_exps) for m in models)
        else:
            runs = batch.runs
        if experiments is not None:
            exps = _coerce_experiments(experiments)
            runs = tuple(run.with_experiments(exps) for run in runs)

        _check_experiment_labels(runs)
        steps = [self.resolve_step(s) for s in batch.steps]
        if any(s.func is _fit for s in steps):
            for run in runs:
                for exper in run.experiments:
                    self.get_fit(exper)

        solver = solver or batch.solver or DEFAULT_SOLVER
        return _Plan(batch_name, batch, main, solver, runs, steps)

    def describe(self, plan: _Plan) -> str:
        """Human-readable summary of a plan (used by ``--dry-run``)."""
        lines = [
            f"Batch {plan.batch_name!r}: main model {plan.main.label!r}, "
            f"solver {plan.solver!r}, {len(plan.runs)} run(s)"
        ]
        for run in plan.runs:
            lines.append(f"  {run.label}")
            for step in plan.steps:
                opts = ", ".join(f"{k}={v!r}" for k, v in step.options.items())
                text = f"{step.name}({opts})"
                if step.per_experiment:
                    if run.experiments:
                        exps = ", ".join(map(_describe_experiment, run.experiments))
                        text += f" x [{exps}]"
                    else:
                        text += "  (skipped: no experiments)"
                lines.append(f"    {text}")
        return "\n".join(lines)

    def run(
        self,
        batch_name: str | None = None,
        *,
        main: SpecInput = None,
        models: Iterable[SpecInput] | None = None,
        experiments: Iterable[SpecInput] | None = None,
        solver: str | None = None,
        continue_on_error: bool = False,
        dry_run: bool = False,
        args: argparse.Namespace | None = None,
        **extra_args: Any,
    ) -> RunReport:
        """Run a batch.

        Parameters
        ----------
        batch_name : str, optional
            Defaults to the registered default batch.
        main, models, experiments, solver
            As for :meth:`plan`.
        continue_on_error : bool, default False
            Record a failing run and move on to the next one instead of
            raising. Failures are listed at the end and in the report.
        dry_run : bool, default False
            Print the plan and return without building models.
        args : argparse.Namespace, optional
            Becomes ``ctx.args``. Defaults to the values of options added with
            :meth:`add_argument`, updated with ``extra_args``.

        Returns
        -------
        RunReport
        """
        plan = self.plan(
            batch_name,
            main=main,
            models=models,
            experiments=experiments,
            solver=solver,
        )
        report = RunReport(plan.batch_name)
        if dry_run:
            print(self.describe(plan))
            return report
        if args is None:
            args = self._default_args(extra_args)
        elif extra_args:
            args = argparse.Namespace(**{**vars(args), **extra_args})

        for item in plan.runs:
            label = item.label
            step_name, exper_label = "build", None
            print(f"\n=== {plan.batch_name}: {label} ===")
            try:
                mod, mod_spec = self.build_model(item, plan.main)
                ctx = RunContext(
                    runner=self,
                    batch_name=plan.batch_name,
                    batch=plan.batch,
                    args=args,
                    main=plan.main,
                    solver=plan.solver,
                    item=item,
                    mod_spec=mod_spec,
                    mod=mod,
                )
                report.contexts.append(ctx)
                for step in plan.steps:
                    step_name, exper_label = step.name, None
                    if not step.per_experiment:
                        ctx.results[step.name] = step.func(ctx, **step.options)
                        continue
                    out = ctx.results.setdefault(step.name, {})
                    for exper in item.experiments:
                        exper_label = exper.label
                        out[exper.label] = step.func(
                            replace(ctx, exper=exper), **step.options
                        )
            except Exception as exc:
                if not continue_on_error:
                    raise
                traceback.print_exc()
                failure = RunFailure(label, step_name, exper_label, exc)
                print(f"FAILED {failure}")
                report.failures.append(failure)

        if report.failures:
            print(f"\n{len(report.failures)} of {len(plan.runs)} run(s) failed:")
            for failure in report.failures:
                print(f"  {failure}")
        return report

    # ------------------------------------------------------------------
    # Command line
    # ------------------------------------------------------------------

    def _add_project_arguments(self, parser: argparse.ArgumentParser) -> None:
        if not self._arguments:
            return
        group = parser.add_argument_group("project options")
        for args, kwargs in self._arguments:
            group.add_argument(*args, **kwargs)

    def _default_args(self, overrides: Mapping[str, Any]) -> argparse.Namespace:
        parser = argparse.ArgumentParser(add_help=False)
        self._add_project_arguments(parser)
        values = vars(parser.parse_args([]))
        unknown = set(overrides) - set(values)
        if unknown:
            raise TypeError(f"Unknown run() arguments: {sorted(unknown)}")
        return argparse.Namespace(**{**values, **overrides})

    def make_parser(self, prog: str | None = None) -> argparse.ArgumentParser:
        """The command-line parser used by :meth:`cli`."""
        default = self.default_batch
        parser = argparse.ArgumentParser(
            prog=prog,
            description=self.description or "Run model batches.",
        )
        parser.add_argument(
            "batch",
            nargs="?",
            help=f"Batch to run (default: {default}). See --list.",
        )
        parser.add_argument(
            "--run-type", dest="run_type", help="Alias for the batch argument."
        )
        parser.add_argument(
            "--main",
            "--main-model",
            dest="main",
            nargs="+",
            metavar="FEATURE",
            help=f"Features of the main model (default: {self.default_main.label!r}).",
        )
        parser.add_argument(
            "--model",
            "--model-spec",
            dest="models",
            action="append",
            metavar="SPEC",
            help=(
                "Run this model instead of the batch's models, with the batch's "
                'experiments; space-separated features, e.g. "baseline labor". '
                "Repeatable."
            ),
        )
        parser.add_argument(
            "--exper",
            dest="experiments",
            action="append",
            metavar="SPEC",
            help="Run this experiment instead of the batch's experiments. Repeatable.",
        )
        parser.add_argument(
            "--solver", help="Solver for the solve and fit steps of this batch."
        )
        parser.add_argument(
            "--list", action="store_true", help="List the batches and exit."
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Show the models, experiments and steps without running them.",
        )
        parser.add_argument(
            "--continue-on-error",
            action="store_true",
            help="Keep going after a run fails; list the failures at the end.",
        )
        self._add_project_arguments(parser)
        return parser

    def cli(self, argv: Sequence[str] | None = None) -> RunReport | None:
        """Parse command-line arguments and run the chosen batch.

        Exits with status 1 if any run failed under ``--continue-on-error``.
        Returns the :class:`RunReport` (``None`` for ``--list``), so
        ``python -i main.py`` leaves it available for inspection.
        """
        parser = self.make_parser()
        args = parser.parse_args(argv)

        if args.batch and args.run_type and args.batch != args.run_type:
            parser.error(
                f"batch {args.batch!r} conflicts with --run-type {args.run_type!r}"
            )
        batch_name = args.batch or args.run_type or self.default_batch
        main = args.main if args.main is not None else None

        if args.list:
            for name, batch in self.get_batches(main).items():
                mark = "*" if name == self.default_batch else " "
                desc = f"  {batch.description}" if batch.description else ""
                print(f"{mark} {name}{desc}")
            return None

        if batch_name is None:
            parser.error("no batch given and no default batch registered")
        models = [m.split() for m in args.models] if args.models else None
        experiments = (
            [e.split() for e in args.experiments] if args.experiments else None
        )
        try:
            report = self.run(
                batch_name,
                main=main,
                models=models,
                experiments=experiments,
                solver=args.solver,
                continue_on_error=args.continue_on_error,
                dry_run=args.dry_run,
                args=args,
            )
        except KeyError as exc:
            if str(exc).strip("'\"").startswith("Unknown batch"):
                parser.error(exc.args[0])
            raise
        if not report.ok:
            sys.exit(1)
        return report
