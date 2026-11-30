"""Tests for the public steady-state cache helpers."""

import json

from equilibrium import has_steady_state, steady_state_path
from equilibrium.settings import get_settings
from equilibrium.utils.io import read_steady_values, steady_state_backups

from .test_load_initial_guess_from_label import create_test_model


def test_steady_state_path_uses_save_dir(tmp_path):
    assert steady_state_path("base", tmp_path) == tmp_path / "base_steady_state.json"

    default = steady_state_path("base")
    assert default == get_settings().paths.save_dir / "base_steady_state.json"


def test_steady_state_path_has_no_side_effects(tmp_path):
    save_dir = tmp_path / "missing"
    steady_state_path("base", save_dir)
    assert not has_steady_state("base", save_dir)
    assert not save_dir.exists()


def test_has_steady_state_main_file(tmp_path):
    assert not has_steady_state("base", tmp_path)
    steady_state_path("base", tmp_path).write_text(json.dumps({"K": 1.0}))
    assert has_steady_state("base", tmp_path)
    assert not has_steady_state("base_labor", tmp_path)


def test_has_steady_state_backups(tmp_path):
    backup_dir = tmp_path / "steady_backups"
    backup_dir.mkdir()
    (backup_dir / "base_steady_state_20260101-120000_abc123.json").write_text("{}")

    assert not has_steady_state("base", tmp_path)
    assert has_steady_state("base", tmp_path, include_backups=True)
    assert len(steady_state_backups("base", tmp_path)) == 1
    assert not has_steady_state("other", tmp_path, include_backups=True)


def test_backups_ignore_prefix_collisions(tmp_path):
    backup_dir = tmp_path / "steady_backups"
    backup_dir.mkdir()
    (backup_dir / "a_steady_state_x_steady_state_20260101-120000_abc.json").write_text(
        "{}"
    )
    assert steady_state_backups("a", tmp_path) == []
    assert len(steady_state_backups("a_steady_state_x", tmp_path)) == 1


def test_readers_use_same_path(tmp_path):
    steady_state_path("base", tmp_path).write_text(json.dumps({"K": 2.0}))
    assert read_steady_values("base", save_dir=tmp_path) == {"K": 2.0}


def test_model_has_steady_state_after_solve():
    mod = create_test_model(label="cache_check")
    mod.finalize()

    assert not mod.has_steady_state()
    assert not has_steady_state("cache_check")
    assert not get_settings().paths.save_dir.exists() or not any(
        get_settings().paths.save_dir.glob("cache_check*")
    )

    mod.solve_steady(calibrate=False, save=True, display=False)

    assert mod.has_steady_state()
    assert has_steady_state("cache_check")
    assert mod.has_steady_state("cache_check")
    assert not mod.has_steady_state("other_label")
    assert mod._steady_snapshot_path() == steady_state_path("cache_check")
