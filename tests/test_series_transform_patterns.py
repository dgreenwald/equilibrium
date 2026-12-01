"""Glob-pattern keys in ``series_transforms``."""

import jax
import numpy as np
import pytest

from equilibrium import SeriesTransform, resolve_series_transform
from equilibrium.solvers.calibration import PointTarget, ShockParam, calibrate
from equilibrium.solvers.det_spec import DetSpec
from equilibrium.solvers.linear import solve_sequence_linear
from equilibrium.solvers.results import DeterministicResult

from .test_calibration import create_simple_model

jax.config.update("jax_enable_x64", True)

PCT = SeriesTransform(diff=True, to_percent=True)
RATE = SeriesTransform(diff=True, scale=400.0)
KY = SeriesTransform(diff=True, scale=25.0)
TRANSFORMS = {"KY": KY, "log_r*": RATE, "log_*": PCT}


@pytest.mark.parametrize(
    "name, expected",
    [
        ("KY", KY),  # exact
        ("log_r5", RATE),  # first matching pattern
        ("log_y", PCT),
        ("LOG_y", None),  # case-sensitive
        ("I", None),
    ],
)
def test_resolution_order(name, expected):
    assert resolve_series_transform(TRANSFORMS, name) is expected


def test_exact_name_beats_earlier_pattern_and_other_globs():
    transforms = {"log_*": PCT, "log_r5": RATE, "x?": KY, "[ab]_z": RATE}
    assert resolve_series_transform(transforms, "log_r5") is RATE
    assert resolve_series_transform(transforms, "x1") is KY
    assert resolve_series_transform(transforms, "b_z") is RATE
    assert resolve_series_transform(None, "log_y") is None
    assert resolve_series_transform({}, "log_y") is None


def test_transform_applies_patterns_to_all_blocks():
    t = np.arange(4, dtype=float)
    result = DeterministicResult(
        UX=np.column_stack([t, t]),
        Z=t[:, None],
        Y=t[:, None],
        var_names=["log_c", "I"],
        exog_names=["log_z"],
        y_names=["log_y"],
    )
    out = result.transform(series_transforms={"log_*": PCT})
    assert np.allclose(out.UX[:, 0], 100 * t)
    assert np.allclose(out.UX[:, 1], t)  # no match: unchanged
    assert np.allclose(out.Z[:, 0], 100 * t)
    assert np.allclose(out.Y[:, 0], 100 * t)


def test_dict_values_and_no_diff_overlay_with_patterns():
    from equilibrium.plot import prepare_deterministic_paths

    t = np.arange(4, dtype=float)
    result = DeterministicResult(
        UX=t[:, None], Z=np.zeros((4, 1)), var_names=["log_c"], exog_names=["z"]
    )
    prep = prepare_deterministic_paths(
        [result],
        include_list=["log_c"],
        result_names=["m"],
        series_transforms={"log_*": {"diff": True, "to_percent": True}},
        overlay_data={"log_c": np.full(4, 0.5)},
        overlay_series_transforms="no_diff",
    )
    assert np.allclose(prep.path_vals[0, :, 0], 100 * t)
    assert np.allclose(prep.path_vals[1, :, 0], 50.0)  # scaled, not differenced


def test_fit_target_on_unlisted_log_variable_is_transformed():
    """A pattern reaches fit targets no list mentions (the import-time-loop bug)."""
    model = create_simple_model(label="test_transform_patterns")
    spec = DetSpec()
    spec.add_shock(0, "Z_til", 0, 0.01)
    path = solve_sequence_linear(
        spec, model, 30, calibrate_initial=False, save_results=False
    ).regimes[0]
    k = path.var_names.index("log_K")
    target = 100 * (path.UX[5, k] - path.UX[0, k])  # percent deviation

    result = calibrate(
        model,
        [PointTarget("log_K", 5, target)],
        [ShockParam("Z_til", 0.005, (0.0, 0.1))],
        solver="linear_sequence",
        spec=DetSpec(Nt=30),
        series_transforms={"log_*": PCT},
        calibrate_initial=False,
        tol=1e-10,
    )
    assert result.success
    assert np.isclose(result.parameters["shock_Z_til_r0_t0"], 0.01, rtol=1e-6)


def test_linear_sequence_fit_does_not_save_each_evaluation(tmp_path, monkeypatch):
    """calibrate(solver="linear_sequence") must not write results per evaluation."""
    import equilibrium.solvers.linear as linear_module

    saved = []
    original = linear_module.solve_sequence_linear

    def spy(*args, **kwargs):
        saved.append(kwargs.get("save_results", True))
        return original(*args, **kwargs)

    monkeypatch.setattr(linear_module, "solve_sequence_linear", spy)
    model = create_simple_model(label="test_transform_patterns_save")
    calibrate(
        model,
        [PointTarget("I", 1, 0.55)],
        [ShockParam("Z_til", 0.005, (0.0, 0.1))],
        solver="linear_sequence",
        spec=DetSpec(Nt=10),
        maxiter=3,
        calibrate_initial=False,
    )
    assert saved and not any(saved)
