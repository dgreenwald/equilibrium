"""Tests for steady-state seeding via ``Model(fallback_labels=...)``."""

import pytest

from equilibrium import has_steady_state, read_steady_values, steady_state_path
from equilibrium.settings import get_settings

from .test_load_initial_guess_from_label import create_test_model


def _solve(mod, **kwargs):
    kwargs.setdefault("calibrate", False)
    kwargs.setdefault("display", False)
    return mod.solve_steady(**kwargs)


def _seeded_from(mod, label):
    """True if mod.init_dict holds the saved steady-state values of ``label``."""
    saved = read_steady_values(label)
    return all(abs(float(mod.init_dict[k]) - saved[k]) < 1e-12 for k in ("log_K", "I"))


@pytest.fixture
def base_model():
    base = create_test_model(label="fb_base")
    assert _solve(base, save=True).success
    return base


def test_no_cache_uses_steady_guess():
    mod = create_test_model(label="fb_fresh")
    assert _solve(mod).success
    assert mod.steady_guess_source == "steady_guess"


def test_fallback_seeds_uncached_model(base_model):
    mod = create_test_model(
        label="fb_variant",
        params={"delta": 0.12},
        fallback_labels=["fb_missing", "fb_base"],
    )
    assert not mod.has_steady_state()

    assert _solve(mod, save=True).success
    assert mod.steady_guess_source == "cached steady state of fallback 'fb_base'"
    assert _seeded_from(mod, "fb_base")


def test_own_cache_preferred_over_fallback(base_model):
    mod = create_test_model(label="fb_variant2", params={"delta": 0.12})
    assert _solve(mod, save=True).success

    again = create_test_model(
        label="fb_variant2", params={"delta": 0.12}, fallback_labels=["fb_base"]
    )
    assert _solve(again).success
    assert again.steady_guess_source == "own cached steady state"
    assert _seeded_from(again, "fb_variant2")


def test_missing_fallbacks_are_skipped():
    mod = create_test_model(label="fb_lonely", fallback_labels=["nope", "also_nope"])
    assert _solve(mod).success
    assert mod.steady_guess_source == "steady_guess"


def test_load_initial_guess_false_ignores_caches(base_model):
    mod = create_test_model(label="fb_base", fallback_labels=["fb_base"])
    assert _solve(mod, load_initial_guess=False).success
    assert mod.steady_guess_source == "steady_guess"


def test_explicit_label_takes_precedence(base_model):
    other = create_test_model(label="fb_other", params={"delta": 0.12})
    assert _solve(other, save=True).success

    mod = create_test_model(label="fb_other", fallback_labels=["fb_other"])
    assert _solve(mod, initial_guess_from_label="fb_base").success
    assert mod.steady_guess_source == "cached steady state of 'fb_base'"


def test_explicit_missing_label_raises():
    mod = create_test_model(label="fb_explicit", fallback_labels=["fb_base"])
    with pytest.raises(FileNotFoundError):
        _solve(mod, initial_guess_from_label="does_not_exist")


def test_fallback_backups_load_fallback_label(base_model, monkeypatch):
    """Retries from a fallback label's backups must load that label's files."""
    # Leave only backups for the base label.
    steady_state_path("fb_base").unlink()
    assert not has_steady_state("fb_base")
    assert has_steady_state("fb_base", include_backups=True)

    mod = create_test_model(label="fb_needs_backup", fallback_labels=["fb_base"])

    real_attempt = mod._solve_steady_attempt
    calls = []

    def only_fallback_backup_succeeds(**kwargs):
        calls.append(
            (kwargs["initial_guess_from_label"], kwargs["backup_to_use"])
        )
        ok = real_attempt(**kwargs)
        return ok and kwargs["initial_guess_from_label"] == "fb_base"

    monkeypatch.setattr(mod, "_solve_steady_attempt", only_fallback_backup_succeeds)

    assert _solve(mod).success
    assert calls[-1] == ("fb_base", 0)
    assert mod.steady_guess_source == "'fb_base' backup #0"


def test_update_copy_keeps_fallback_labels():
    mod = create_test_model(label="fb_copy", fallback_labels=["a", "b"])
    copy = mod.update_copy(params={"delta": 0.12}, label="fb_copy2")
    assert copy.fallback_labels == ["a", "b"]


def test_no_duplicate_submodel_snapshots(base_model):
    save_dir = get_settings().paths.save_dir
    assert has_steady_state("fb_base")
    assert not (save_dir / "fb_base_steady_steady_state.json").exists()
    assert not (save_dir / "fb_base_steady_cal_steady_state.json").exists()


def test_scratch_attempt_does_not_reuse_loaded_guess(base_model, monkeypatch):
    """The steady_guess attempt must start from the model's own guesses."""
    mod = create_test_model(label="fb_scratch", fallback_labels=["fb_base"])
    base_init = dict(mod.init_dict)
    real_attempt = mod._solve_steady_attempt
    seen = []

    def fail_loaded_attempts(**kwargs):
        if not kwargs["load_initial_guess"]:
            seen.append(dict(mod.init_dict))
        ok = real_attempt(**kwargs)
        return ok and not kwargs["load_initial_guess"]

    monkeypatch.setattr(mod, "_solve_steady_attempt", fail_loaded_attempts)
    assert _solve(mod).success
    assert mod.steady_guess_source == "steady_guess"
    assert seen and seen[0] == base_init
