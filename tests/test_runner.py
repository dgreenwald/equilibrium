#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for equilibrium.runner (batches, steps, CLI) with a fake model."""

import pytest

from equilibrium import ModSpec, RunItem
from equilibrium.runner import (
    BUILTIN_STEPS,
    Batch,
    Experiment,
    Runner,
    Step,
    experiment_step,
)


class FakeModel:
    def __init__(self, label, flags, params, fallback_labels):
        self.label = label
        self.flags = flags
        self.params = params
        self.fallback_labels = fallback_labels
        self.calls = []

    def solve_steady(self, **kwargs):
        self.calls.append(("solve_steady", kwargs))
        return "steady-result"

    def linearize(self):
        self.calls.append(("linearize", {}))

    def compute_linear_irfs(self, Nt, **kwargs):
        self.calls.append(("irfs", {"Nt": Nt, **kwargs}))
        return "irfs-result"


def create_model(flags, params=None, label="x", fallback_labels=None):
    return FakeModel(label, flags, params, fallback_labels)


def configure_model(mod_spec):
    flags = {"labor": "labor" in mod_spec}
    return flags, {}, ModSpec.coerce(mod_spec)


def make_runner(**kwargs):
    defaults = dict(
        create_model=create_model,
        configure_model=configure_model,
        horizons={"irfs": 12, "deterministic": 50, "linear_sequence": 30},
    )
    return Runner(**{**defaults, **kwargs})


# -----------------------------------------------------------------------------
# Step and Batch
# -----------------------------------------------------------------------------


def test_step_repr_and_name():
    def my_step(ctx):
        pass

    assert repr(Step("irfs", Nt=8)) == "Step('irfs', Nt=8)"
    assert Step(my_step).name == "my_step"
    assert Step.coerce("steady") == Step("steady")
    with pytest.raises(TypeError):
        Step(3)


def test_batch_default_experiments():
    batch = Batch(
        models=["a", ["a", "b"], RunItem("c", ["own"])],
        experiments=["e1", ["e2", "news"]],
        steps=["steady"],
    )
    assert [r.label for r in batch.runs] == ["a", "a_b", "c"]
    assert batch.runs[0].experiment_labels == ("e1", "e2_news")
    assert batch.runs[2].experiment_labels == ("own",)
    assert [e.label for e in batch.default_experiments()] == ["e1", "e2_news"]

    no_default = Batch(
        models=[RunItem("a", ["x", "y"]), RunItem("b", ["y", "z"])], steps=[]
    )
    assert [e.label for e in no_default.default_experiments()] == ["x", "y", "z"]


def test_batch_rejects_bare_strings():
    with pytest.raises(TypeError):
        Batch(models="baseline", steps=["steady"])
    with pytest.raises(TypeError):
        Batch(models=["a"], experiments="tfp_shock", steps=[])


# -----------------------------------------------------------------------------
# Step resolution and options
# -----------------------------------------------------------------------------


def test_resolve_builtin_registered_and_unknown():
    runner = make_runner(step_options={"steady": {"save_tex": True}})

    @runner.step
    @experiment_step
    def beta_fit(ctx):
        pass

    planned = runner.resolve_step(Step("steady", verbose_iterations=True))
    assert planned.func is BUILTIN_STEPS["steady"]
    assert planned.options == {"save_tex": True, "verbose_iterations": True}
    assert not planned.per_experiment

    assert runner.resolve_step("beta_fit").per_experiment
    # A registered function passed directly uses its registered name.
    assert runner.resolve_step(beta_fit).name == "beta_fit"
    assert runner.resolve_step("solve").per_experiment

    with pytest.raises(ValueError, match="Unknown step 'irf'"):
        runner.resolve_step("irf")


def test_step_options_override_order():
    runner = make_runner(step_options={"irfs": {"Nt": 5, "drop_initial": False}})
    planned = runner.resolve_step(Step("irfs", Nt=8))
    assert planned.options == {"Nt": 8, "drop_initial": False}


def test_register_rejects_builtin_name():
    runner = make_runner()
    with pytest.raises(ValueError, match="built-in"):

        @runner.step(name="steady")
        def my_steady(ctx):
            pass


# -----------------------------------------------------------------------------
# Running
# -----------------------------------------------------------------------------


def test_run_steps_in_order_with_contexts():
    runner = make_runner(step_options={"irfs": {"drop_initial": False}})
    seen = []

    def model_step(ctx):
        seen.append(("model", ctx.mod.label, ctx.exper))
        return ctx.results["steady"]

    @experiment_step
    def exper_step(ctx, *, scale=1):
        seen.append(("exper", ctx.mod.label, ctx.exper.label, scale))
        return ctx.exper.label * scale

    @runner.batches(default="main", main=["base"])
    def batches(main):
        return {
            "main": Batch(
                models=[main, main + "labor"],
                experiments=["e1", "e2"],
                steps=["steady", "irfs", model_step, Step(exper_step, scale=2)],
            )
        }

    report = runner.run()
    assert report.ok
    assert [c.mod.label for c in report.contexts] == ["base", "base_labor"]
    assert seen == [
        ("model", "base", None),
        ("exper", "base", "e1", 2),
        ("exper", "base", "e2", 2),
        ("model", "base_labor", None),
        ("exper", "base_labor", "e1", 2),
        ("exper", "base_labor", "e2", 2),
    ]
    ctx = report["base_labor"]
    assert ctx.mod.flags == {"labor": True}
    assert ctx.results["model_step"] == "steady-result"
    assert ctx.results["exper_step"] == {"e1": "e1e1", "e2": "e2e2"}
    assert ctx.mod.calls == [
        ("solve_steady", {"calibrate": True, "save": True}),
        ("linearize", {}),
        ("irfs", {"Nt": 12, "drop_initial": False}),
    ]


def test_experiment_step_skipped_without_experiments():
    runner = make_runner()
    calls = []

    @experiment_step
    def exper_step(ctx):
        calls.append(ctx.exper)

    @runner.batches(main="base")
    def batches(main):
        return {"b": Batch(models=[main], steps=[exper_step])}

    report = runner.run("b")
    assert calls == []
    assert report["base"].results["exper_step"] == {}


def test_models_and_experiments_overrides():
    runner = make_runner()

    @runner.batches(main="base")
    def batches(main):
        return {
            "b": Batch(
                models=[main, RunItem(main + "x", ["other"])],
                experiments=["e1"],
                steps=[],
                solver="linear_sequence",
            )
        }

    plan = runner.plan("b", models=[["base", "labor"]])
    assert [(r.label, r.experiment_labels) for r in plan.runs] == [
        ("base_labor", ("e1",))
    ]
    assert plan.solver == "linear_sequence"

    plan = runner.plan("b", experiments=["e9"], solver="deterministic")
    assert [r.experiment_labels for r in plan.runs] == [("e9",), ("e9",)]
    assert plan.solver == "deterministic"

    plan = runner.plan("b", main=["new"])
    assert [r.label for r in plan.runs] == ["new", "new_x"]


def test_unknown_batch_and_fit_are_caught_before_running():
    runner = make_runner(fits={"good_fit": object()})

    @runner.batches(main="base")
    def batches(main):
        return {"fit": Batch(models=[main], experiments=["bad_fit"], steps=["fit"])}

    with pytest.raises(KeyError, match="Unknown batch"):
        runner.plan("nope")
    with pytest.raises(KeyError, match="Unknown fit 'bad_fit'"):
        runner.plan("fit")


def test_fallback_labels():
    runner = make_runner(init_from={"base_labor": ["base_x", "base"]})
    main = ModSpec("base")
    assert runner.fallback_labels(ModSpec(["base", "labor"]), main) == [
        "base_x",
        "base",
    ]
    assert runner.fallback_labels(main, main) == []

    runner = make_runner(
        init_from=lambda spec: ["cs"] if "cs" in spec else [],
        fallback_to_main=False,
    )
    assert runner.fallback_labels(ModSpec(["cs", "no_mtm"]), main) == ["cs"]
    assert runner.fallback_labels(ModSpec("cs"), main) == []


def test_continue_on_error_records_failures(capsys):
    runner = make_runner()

    def boom(ctx):
        if "bad" in ctx.mod_spec:
            raise RuntimeError("diverged")

    after = []

    @runner.batches(main="base")
    def batches(main):
        return {
            "b": Batch(
                models=[main + "bad", main],
                steps=[boom, lambda ctx: after.append(ctx.mod.label)],
            )
        }

    with pytest.raises(RuntimeError, match="diverged"):
        runner.run("b")

    after.clear()
    report = runner.run("b", continue_on_error=True)
    assert not report.ok
    assert after == ["base"]
    (failure,) = report.failures
    assert (failure.label, failure.step) == ("base_bad", "boom")
    assert "1 of 2 run(s) failed" in capsys.readouterr().out


def test_dry_run_builds_nothing(capsys):
    built = []

    def tracking_create(*args, **kwargs):
        built.append(kwargs["label"])
        return create_model(*args, **kwargs)

    runner = make_runner(
        create_model=tracking_create, step_options={"steady": {"save_tex": True}}
    )

    @runner.batches(main="base")
    def batches(main):
        return {
            "det": Batch(
                models=[main, RunItem(main + "labor")],
                experiments=["e1", "e2"],
                steps=["steady", Step("solve", Nt=10)],
            )
        }

    runner.run("det", dry_run=True)
    out = capsys.readouterr().out
    assert built == []
    assert "steady(save_tex=True)" in out
    assert "solve(Nt=10) x [e1, e2]" in out
    assert "solve(Nt=10)  (skipped: no experiments)" in out


def test_solve_step_uses_solver_y_init_and_experiment_kwargs(monkeypatch):
    from equilibrium.solvers import deterministic, linear

    calls = []

    class Spec:
        y_init = "Y0"

    def configure_experiment(exper, *, mod_spec, mod, source=None):
        calls.append(("configure", exper.label, mod_spec.label, source))
        return Spec(), exper

    monkeypatch.setattr(
        deterministic,
        "solve_sequence",
        lambda spec, mod, Nt, **kw: calls.append(("det", Nt, kw)),
    )
    monkeypatch.setattr(
        linear,
        "solve_sequence_linear",
        lambda spec, mod, Nt, **kw: calls.append(("lin", Nt, kw)),
    )

    runner = make_runner(configure_experiment=configure_experiment)

    @runner.batches(main="base")
    def batches(main):
        return {
            "det": Batch(
                models=[main],
                experiments=["e1", Experiment("e2", label="e2_alt", source=main)],
                steps=["solve"],
            )
        }

    runner.run("det")
    runner.run("det", solver="linear_sequence", experiments=["e1"])
    assert calls == [
        ("configure", "e1", "base", None),
        ("det", 50, {"save_regime_steady": True, "y_init": "Y0"}),
        ("configure", "e2_alt", "base", ModSpec("base")),
        ("det", 50, {"save_regime_steady": True, "y_init": "Y0"}),
        ("configure", "e1", "base", None),
        ("lin", 30, {"y_init": "Y0"}),
    ]

    with pytest.raises(ValueError, match="solve step supports"):
        runner.run("det", solver="linear_irf")
    with pytest.raises(TypeError, match="Unknown run"):
        runner.run("det", nope=1)


def test_fit_step_passes_experiment_kwargs(monkeypatch):
    from equilibrium.solvers import fitting

    calls = []

    def fake_run_fit(mod, fit, *, solver, build_spec, mod_spec, **kw):
        calls.append((fit, solver, build_spec.keywords, kw))

    monkeypatch.setattr(fitting, "run_fit", fake_run_fit)

    def configure_experiment(exper, *, mod_spec, mod, **kwargs):
        raise AssertionError("not called by the fake run_fit")

    runner = make_runner(
        configure_experiment=configure_experiment,
        fits={"my_fit": "FIT"},
        series_transforms={"x": 1},
    )

    @runner.batches(main="base")
    def batches(main):
        return {
            "fit": Batch(
                models=[main],
                experiments=[Experiment("my_fit", label="my_fit_src", source="s")],
                steps=[Step("fit", save_tex=True)],
                solver="linear_sequence",
            )
        }

    runner.run("fit")
    assert calls == [
        (
            "FIT",
            "linear_sequence",
            {"source": "s"},
            {"save_tex": True, "series_transforms": {"x": 1}},
        )
    ]


class TestExperiment:
    def test_label_kwargs_and_coercion(self):
        exp = Experiment(["replay", "from_fit"], source=["baseline"])
        assert exp.label == "replay_from_fit"
        assert exp.kwargs == {"source": ["baseline"]}
        assert "replay" in exp
        assert ModSpec.coerce(exp) is exp
        assert RunItem("m", [exp]).experiments[0] is exp

        named = Experiment("replay", label="replay_alt", source="x")
        assert named.label == "replay_alt"
        assert named.feature_label == "replay"
        assert Experiment(named, scale=2).kwargs == {"source": "x", "scale": 2}
        assert Experiment(named).label == "replay_alt"

    def test_arithmetic_keeps_kwargs_drops_label(self):
        exp = Experiment("replay", label="alt", source="x")
        plus = exp + "news"
        assert isinstance(plus, Experiment)
        assert plus.features == ["replay", "news"]
        assert plus.label == "replay_news"
        assert plus.kwargs == {"source": "x"}
        assert (plus - "news").kwargs == {"source": "x"}
        left = ["base"] + Experiment("replay", source="x")
        assert left.features == ["base", "replay"] and left.kwargs == {"source": "x"}

    def test_equality_and_hash(self):
        assert Experiment("a") == ModSpec("a")
        assert ModSpec("a") == Experiment("a")
        assert hash(Experiment("a")) == hash(ModSpec("a"))
        assert Experiment("a", s=1) != ModSpec("a")
        assert Experiment("a", s=[1]) == Experiment("a", s=[1])
        assert Experiment("a", s=[1]) != Experiment("a", s=[2])
        assert len({Experiment("a", s=[1]), Experiment("a", s=[1])}) == 1
        assert repr(Experiment("a", label="b", s=1)) == (
            "Experiment(['a'], label='b', s=1)"
        )

    def test_duplicate_labels_rejected(self):
        runner = make_runner()

        @runner.batches(main="base")
        def batches(main):
            return {
                "bad": Batch(
                    models=[main],
                    experiments=[
                        Experiment("r", source="a"),
                        Experiment("r", source="b"),
                    ],
                    steps=[],
                ),
                "ok": Batch(
                    models=[main],
                    experiments=[
                        Experiment("r", source="a"),
                        Experiment("r", label="r_b", source="b"),
                    ],
                    steps=[],
                ),
                "dup_same": Batch(models=[main], experiments=["r", "r"], steps=[]),
            }

        with pytest.raises(ValueError, match="two different experiments labeled 'r'"):
            runner.plan("bad")
        runner.plan("ok")
        runner.plan("dup_same")

    def test_dry_run_shows_kwargs(self, capsys):
        runner = make_runner()

        @runner.batches(main="base")
        def batches(main):
            return {
                "b": Batch(
                    models=[main],
                    experiments=[Experiment("r", source="a")],
                    steps=["solve"],
                )
            }

        runner.run("b", dry_run=True)
        assert "solve() x [r(source='a')]" in capsys.readouterr().out


# -----------------------------------------------------------------------------
# Command line
# -----------------------------------------------------------------------------


def make_cli_runner(record):
    runner = make_runner()
    runner.add_argument("--flavor", default="plain")

    def note(ctx):
        record.append(
            (ctx.batch_name, ctx.mod.label, ctx.item.experiment_labels, ctx.args.flavor)
        )

    @runner.batches(default="steady", main=["base"])
    def batches(main):
        return {
            "steady": Batch(models=[main], steps=[note], description="Steady states"),
            "det": Batch(models=[main], experiments=["e1"], steps=[note]),
        }

    return runner


def test_cli_default_alias_and_overrides():
    record = []
    runner = make_cli_runner(record)

    runner.cli([])
    runner.cli(["--run-type", "det", "--main", "base", "labor"])
    runner.cli(["det", "--model", "m1 x", "--model", "m2", "--flavor", "spicy"])
    runner.cli(["det", "--exper", "e2 news"])
    assert record == [
        ("steady", "base", (), "plain"),
        ("det", "base_labor", ("e1",), "plain"),
        ("det", "m1_x", ("e1",), "spicy"),
        ("det", "m2", ("e1",), "spicy"),
        ("det", "base", ("e2_news",), "plain"),
    ]


def test_cli_list_and_errors(capsys):
    record = []
    runner = make_cli_runner(record)

    assert runner.cli(["--list"]) is None
    out = capsys.readouterr().out
    assert "* steady  Steady states" in out
    assert "  det" in out

    with pytest.raises(SystemExit):
        runner.cli(["nope"])
    assert "Unknown batch 'nope'" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        runner.cli(["det", "--run-type", "steady"])
    assert record == []


def test_cli_exit_code_on_failure():
    runner = make_runner()

    def boom(ctx):
        raise RuntimeError("x")

    @runner.batches(main="base")
    def batches(main):
        return {"b": Batch(models=[main], steps=[boom])}

    with pytest.raises(SystemExit) as exc:
        runner.cli(["b", "--continue-on-error"])
    assert exc.value.code == 1
