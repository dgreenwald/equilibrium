"""Tests for ``solve_steady(raise_on_failure=...)`` and ``SteadyStateError``."""

import pytest

from equilibrium import Model, SteadyStateError

from .test_load_initial_guess_from_label import create_test_model


def impossible_model(label="impossible"):
    """Calibration target K = -1 cannot be met because K = exp(log_K) > 0."""
    mod = create_test_model(label=label)
    mod.rules["calibration"]["bet"] = "K + 1.0"
    mod.finalize()
    return mod


def test_failure_raises_by_default():
    mod = impossible_model()
    with pytest.raises(SteadyStateError) as excinfo:
        mod.solve_steady(calibrate=True, display=False)

    err = excinfo.value
    assert isinstance(err, RuntimeError)
    assert err.label == "impossible"
    assert err.attempts == ["steady_guess"]
    assert err.result is mod.res_steady
    assert err.residual_norm is not None and err.residual_norm > 1e-6
    names = [name for name, _ in err.worst_residuals]
    assert names[0] == "bet (calibration)"
    assert "log_K (transition)" in names
    assert "I (optimality)" in names

    text = str(err)
    assert "'impossible'" in text
    assert "raise_on_failure=False" in text


def test_raise_on_failure_false_returns_result():
    mod = impossible_model()
    result = mod.solve_steady(calibrate=True, display=False, raise_on_failure=False)
    assert not result.success
    assert result is mod.res_steady


def test_error_lists_all_attempts(tmp_path):
    good = create_test_model(label="error_base")
    good.solve_steady(calibrate=False, save=True, display=False)

    mod = create_test_model(label="error_variant", fallback_labels=["error_base"])
    mod.rules["calibration"]["bet"] = "K + 1.0"
    mod.finalize()
    with pytest.raises(SteadyStateError) as excinfo:
        mod.solve_steady(calibrate=True, display=False)
    assert excinfo.value.attempts[:2] == [
        "cached steady state of fallback 'error_base'",
        "steady_guess",
    ]


def test_success_does_not_raise():
    mod = create_test_model(label="fine")
    result = mod.solve_steady(calibrate=False, display=False)
    assert result.success


def test_retries_happen_before_raising(monkeypatch):
    """A failure in an early attempt must not raise if a later one succeeds."""
    good = create_test_model(label="retry_base")
    good.solve_steady(calibrate=False, save=True, display=False)

    mod = create_test_model(label="retry_variant", fallback_labels=["retry_base"])
    real_attempt = mod._solve_steady_attempt

    def fail_cached_attempts(**kwargs):
        ok = real_attempt(**kwargs)
        return ok and not kwargs["load_initial_guess"]

    monkeypatch.setattr(mod, "_solve_steady_attempt", fail_cached_attempts)
    mod.res_steady = None
    result = mod.solve_steady(calibrate=False, display=False)
    assert result.success
    assert mod.steady_guess_source == "steady_guess"


def test_exported_from_model_package():
    from equilibrium.model import SteadyStateError as FromModel

    assert FromModel is SteadyStateError
    assert Model is not None
