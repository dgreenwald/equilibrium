"""Tests for FitSpec / run_fit and the CalibrationResult summary helpers."""

import jax
import numpy as np
import pytest

from equilibrium import (
    FitSpec,
    FunctionalTarget,
    ModelParam,
    PointTarget,
    ShockParam,
    fit_label,
    read_calibrated_params,
    run_fit,
)
from equilibrium.solvers.det_spec import DetSpec
from equilibrium.solvers.linear import solve_sequence_linear
from equilibrium.solvers.linear_spec import LinearSpec

from .test_calibration import create_simple_model

jax.config.update("jax_enable_x64", True)

NT = 40
SHOCK = 0.01
KEY = "shock_Z_til_r0_t0"


@pytest.fixture(scope="module")
def model():
    return create_simple_model(label="test_fitting")


@pytest.fixture(scope="module")
def reference(model):
    """Linear-sequence path for a SHOCK-sized period-0 shock."""
    spec = DetSpec()
    spec.add_shock(0, "Z_til", 0, SHOCK)
    path = solve_sequence_linear(spec, model, NT, save_results=False).regimes[0]
    return path


def _spec(**kwargs):
    det_spec = DetSpec()
    det_spec.add_shock(0, "Z_til", 0, 0.0)
    defaults = dict(
        name="shock_fit",
        experiment=det_spec,
        Nt={"linear_sequence": NT},
        params=[ShockParam("Z_til", 0.005, (0.0, 0.1))],
        targets=[PointTarget("I", 1, 0.0)],
        options={"tol": 1e-10},
    )
    defaults.update(kwargs)
    return FitSpec(**defaults)


def _target_I(reference, time):
    i = reference.var_names.index("I")
    return PointTarget("I", time, float(reference.UX[time, i]))


# -- construction -------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"Nt": {"nonlinear": 10}}, "unknown solver"),
        ({"Nt": {"linear_sequence": 0}}, "positive int"),
        ({"Nt": {"linear_irf": 10}}, "requires a LinearSpec"),
        ({"targets": [PointTarget("I", NT, 0.0)]}, "beyond"),
        (
            {"params": [ShockParam("Z_til", 0.0, (0, 1))] * 2},
            "duplicate params",
        ),
        ({"guess_overrides": {"m": {"nope": 1.0}}}, "unknown params"),
        ({"guess_overrides": {"m": {KEY: 5.0}}}, "outside"),
        ({"options": {"tolerance": 1e-8}}, "unknown options"),
        ({"options": {"label": "x"}}, "set by run_fit"),
        ({"params": []}, "params must not be empty"),
    ],
)
def test_construction_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _spec(**kwargs)


def test_problems_are_collected():
    with pytest.raises(ValueError) as exc:
        _spec(Nt={"nonlinear": 10}, options={"tolerance": 1})
    assert "unknown solver" in str(exc.value)
    assert "unknown options" in str(exc.value)


def test_shock_param_initial_outside_bounds():
    with pytest.raises(ValueError, match="outside"):
        ShockParam("Z_til", 2.0, (0.0, 1.0))


def test_params_for_applies_overrides_per_model():
    fit = _spec(guess_overrides={"variant": {KEY: 0.02}})
    assert fit.params_for("variant")[0].initial == 0.02
    assert fit.params_for("other")[0].initial == 0.005
    assert fit.params[0].initial == 0.005
    assert fit.solvers == ("linear_sequence",)


def test_same_shock_in_two_periods_is_allowed():
    fit = _spec(
        params=[
            ShockParam("Z_til", 0.0, (0, 1), period=0),
            ShockParam("Z_til", 0.0, (0, 1), period=1),
        ]
    )
    assert len(fit.params) == 2


def test_fit_label():
    assert fit_label("m", "f", "deterministic") == "m_f_deterministic"


# -- run_fit ------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["linear_sequence", "deterministic"])
def test_run_fit_recovers_shock_and_saves(model, reference, tmp_path, solver):
    fit = _spec(
        Nt={solver: NT},
        targets=[_target_I(reference, 1)],
        options={"tol": 1e-10, "save_dir": tmp_path},
    )
    result = run_fit(model, fit, solver=solver, print_summary=False)

    assert result.success
    # Deterministic is nonlinear, so it matches the linear target only roughly.
    rtol = 1e-6 if solver == "linear_sequence" else 5e-2
    assert np.isclose(result.parameters[KEY], SHOCK, rtol=rtol)
    label = fit_label(model.label, "shock_fit", solver)
    assert result.label == label
    saved = read_calibrated_params(label, save_dir=tmp_path)
    assert np.isclose(saved[KEY], result.parameters[KEY])


def test_build_spec_callback(model, reference, tmp_path):
    calls = {}

    def build_spec(experiment, *, mod_spec, mod, Nt):
        calls.update(experiment=experiment, mod_spec=mod_spec, mod=mod, Nt=Nt)
        spec = DetSpec(Nt=Nt)
        spec.add_shock(0, "Z_til", 0, 0.0)
        return spec, experiment

    fit = _spec(
        experiment=["tfp", "small"],
        targets=[_target_I(reference, 1)],
        options={"tol": 1e-10, "save_dir": tmp_path},
    )
    result = run_fit(
        model, fit, solver="linear_sequence", build_spec=build_spec, print_summary=False
    )
    assert result.success
    assert calls["experiment"].features == ["tfp", "small"]
    assert calls["mod_spec"] == model.label
    assert calls["mod"] is model
    assert calls["Nt"] == NT


def test_named_experiment_requires_build_spec(model):
    with pytest.raises(ValueError, match="build_spec"):
        run_fit(model, _spec(experiment="tfp"), solver="linear_sequence")


def test_unknown_solver_for_fit(model):
    with pytest.raises(ValueError, match="no horizon"):
        run_fit(model, _spec(), solver="deterministic")


def test_model_mismatch_reported_before_calibrating(model):
    fit = _spec(
        params=[ModelParam("nope", 1.0, (0, 2)), ShockParam("eps", 0.0, (0, 1))],
        targets=[PointTarget("missing", 1, 0.0)],
    )
    with pytest.raises(ValueError) as exc:
        run_fit(model, fit, solver="linear_sequence")
    text = str(exc.value)
    assert "'nope' is not a model parameter" in text
    assert "'eps' is not a model shock" in text
    assert "'missing' is not in the model" in text


def test_linear_irf_with_initial_row(model, tmp_path):
    irf = model.linear_mod.compute_irfs(NT, drop_initial=False)["Z_til"]
    i = irf.var_names.index("I")
    fit = _spec(
        experiment=LinearSpec("Z_til", Nt=NT, drop_initial=False),
        Nt={"linear_irf": NT},
        targets=[PointTarget("I", 1, SHOCK * float(irf.UX[1, i]))],
        # The target comes from the model as solved (calibrate=False).
        options={"tol": 1e-10, "save_dir": tmp_path, "calibrate_initial": False},
    )
    result = run_fit(model, fit, solver="linear_irf", print_summary=False)
    assert np.isclose(result.parameters[KEY], SHOCK, rtol=1e-6)


def test_solution_builder_routes_to_calibrate_custom(model, tmp_path):
    def builder(candidate):
        spec = DetSpec()
        spec.add_shock(0, "Z_til", 0, SHOCK)
        return solve_sequence_linear(spec, candidate, NT, save_results=False).regimes[0]

    target_K = float(builder(model).UX[5, model.var_lists["u"].__len__()])
    fit = FitSpec(
        name="custom_fit",
        experiment="unused",
        Nt={"custom": NT},
        params=[ModelParam("delta", 0.12, (0.05, 0.2))],
        targets=[PointTarget("log_K", 5, target_K)],
        options={"tol": 1e-8, "save_dir": tmp_path},
    )
    result = run_fit(
        model, fit, solver="custom", solution_builder=builder, print_summary=False
    )
    assert result.success
    assert np.isclose(result.parameters["delta"], 0.1, rtol=1e-4)
    assert result.label == fit_label(model.label, "custom_fit", "custom")


def test_solution_builder_rejects_shock_params(model):
    with pytest.raises(TypeError, match="only support ModelParam"):
        run_fit(model, _spec(), solver="linear_sequence", solution_builder=lambda m: m)


def test_custom_solver_requires_builder(model):
    fit = _spec(experiment="unused", Nt={"custom": NT})
    with pytest.raises(ValueError, match="requires solution_builder"):
        run_fit(model, fit, solver="custom")


def test_overrides_warm_start_from_saved(model, reference, tmp_path):
    fit = _spec(
        targets=[_target_I(reference, 1)],
        options={"tol": 1e-10, "save_dir": tmp_path},
    )
    first = run_fit(model, fit, solver="linear_sequence", print_summary=False)
    second = run_fit(
        model,
        fit,
        solver="linear_sequence",
        print_summary=False,
        initialize_from_saved=True,
    )
    assert second.success
    assert second.iterations <= first.iterations


# -- summaries ----------------------------------------------------------------


def test_summary_and_target_table(model, reference, tmp_path, capsys):
    i = reference.var_names.index("I")
    values = np.array([reference.UX[2, i], reference.UX[3, i]])

    def two_periods(solution):
        return solution.UX[[2, 3], i] - values

    fit = _spec(
        targets=[
            _target_I(reference, 1),
            FunctionalTarget(
                func=two_periods,
                description="I path",
                names=["I_2", "I_3"],
                target_values=values,
            ),
        ],
        options={"tol": 1e-10, "save_dir": tmp_path},
    )
    result = run_fit(model, fit, solver="linear_sequence")

    rows = result.target_table()
    assert [row["target"] for row in rows] == ["I[1]", "I_2", "I_3"]
    for row in rows:
        assert np.isclose(row["model"], row["target_value"] + row["error"])
        assert abs(row["error"]) < 1e-6

    out = capsys.readouterr().out
    assert "Z_til" in out and "I_2" in out and "success" in out


def test_functional_target_without_values_has_no_model_column():
    from equilibrium import CalibrationResult

    result = CalibrationResult(
        parameters={"a": 1.0},
        success=True,
        residual=0.0,
        target_details=[
            {
                "type": "functional",
                "description": "moments",
                "errors": [0.1, -0.2],
                "weights": [1.0, 1.0],
                "names": None,
                "target_values": None,
            }
        ],
    )
    rows = result.target_table()
    assert [row["target"] for row in rows] == ["moments[0]", "moments[1]"]
    assert rows[0]["model"] is None
    assert "moments[1]" in result.summary()


def test_functional_target_length_mismatch():
    with pytest.raises(ValueError, match="lengths must agree"):
        FunctionalTarget(func=lambda s: 0.0, names=["a", "b"], target_values=[1.0])
