"""Tests for the ``equilibrium init`` project scaffold."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from equilibrium.cli.main import main as cli_main
from equilibrium.cli.scaffold import (
    get_template_dir,
    output_relpath,
    render_template,
    scaffold_project,
)

EXPECTED_FILES = {
    "main.py",
    "model.py",
    "blocks.py",
    "parameters.py",
    "specifications.py",
    "fit_specifications.py",
    "data_manager.py",
    "constants.py",
    "plot_utils.py",
    "plot_irfs.py",
    "plot_deterministic.py",
    "Makefile",
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    ".gitignore",
    ".env",
    "data/README.md",
}


def _project_files(path: Path) -> set[str]:
    return {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("blank", [False, True])
def test_scaffold_creates_expected_files(tmp_path, blank):
    project = scaffold_project("my-proj", blank=blank, parent_dir=tmp_path)

    assert project == (tmp_path / "my-proj").resolve()
    assert _project_files(project) == EXPECTED_FILES

    for path in project.rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text()
        assert "{{" not in text, f"unrendered placeholder in {path.name}"
        assert ">>> example" not in text and "<<< example" not in text
        assert "# blank:" not in text
        if path.suffix == ".py":
            compile(text, str(path), "exec")

    assert (project / "CLAUDE.md").read_text().strip() == "@AGENTS.md"
    assert "MY_PROJ_DATA_FILE" in (project / "constants.py").read_text()


def test_blank_scaffold_omits_example(tmp_path):
    example = scaffold_project("ex", parent_dir=tmp_path)
    blank = scaffold_project("bl", blank=True, parent_dir=tmp_path)

    assert "labor_supply_block" in (example / "blocks.py").read_text()
    assert "labor_supply_block" not in (blank / "blocks.py").read_text()
    assert "tfp_fit" not in (blank / "fit_specifications.py").read_text()
    assert 'mod.rules["optimality"] += []' in (blank / "model.py").read_text()


def test_every_template_is_rendered(tmp_path):
    project = scaffold_project("p", parent_dir=tmp_path)
    template_dir = get_template_dir()
    for template in template_dir.rglob("*.template"):
        rel = output_relpath(template.relative_to(template_dir))
        assert (project / rel).exists(), rel


def test_existing_directory_requires_force(tmp_path):
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "model.py").write_text("# mine\n")

    with pytest.raises(SystemExit):
        scaffold_project("proj", parent_dir=tmp_path)

    scaffold_project("proj", force=True, parent_dir=tmp_path)
    assert (tmp_path / "proj" / "model.py").read_text() == "# mine\n"
    assert (tmp_path / "proj" / "main.py").exists()


def test_cli_init(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli_main(["init", "cli_proj", "--blank"])
    assert (tmp_path / "cli_proj" / "main.py").exists()


def test_render_template_markers():
    text = (
        "a = {{PROJECT_NAME}}\n"
        "# >>> example\n"
        "b = 1\n"
        "# <<< example\n"
        "    # blank: c = 2\n"
        "    # blank:\n"
    )
    reps = {"PROJECT_NAME": "x"}
    assert render_template(text, reps, blank=False) == "a = x\nb = 1\n"
    assert render_template(text, reps, blank=True) == "a = x\n    c = 2\n"

    with pytest.raises(ValueError):
        render_template("# >>> example\nb = 1\n", reps, blank=False)


def test_scaffold_runs_steady_and_irfs(tmp_path):
    """End-to-end: the example project solves out of the box."""
    project = scaffold_project("e2e", parent_dir=tmp_path)
    env = {
        **os.environ,
        "EQUILIBRIUM_PATHS__DATA_DIR": str(tmp_path / "output"),
        "MPLBACKEND": "Agg",
    }
    for args in (
        ["--run-type", "irfs", "--model-spec", "baseline"],
        ["--run-type", "linear_sequence", "--model-spec", "baseline"],
        ["--run-type", "fit_linear_sequence", "--model-spec", "baseline"],
    ):
        proc = subprocess.run(
            [sys.executable, "main.py", *args],
            cwd=project,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
        if args[1] == "fit_linear_sequence":
            assert "baseline_tfp_fit_linear_sequence: success" in proc.stdout
