"""Project scaffolding utilities.

Every ``*.template`` file under ``templates/project_scaffold`` is copied into
the new project with the ``.template`` suffix removed. ``gitignore.template``
and ``env.template`` become the dotfiles ``.gitignore`` and ``.env``.

Templates may contain:

- ``{{PROJECT_NAME}}`` (directory name), ``{{PROJECT_SLUG}}`` (lowercase
  identifier) and ``{{PROJECT_ENV}}`` (uppercase identifier, used as an
  environment variable prefix).
- Example blocks delimited by lines containing ``# >>> example`` and
  ``# <<< example``. They are kept (minus the marker lines) by default and
  dropped when scaffolding with ``blank=True``.
- Lines of the form ``# blank: <code>``. They are dropped by default and
  replaced by ``<code>`` (same indentation) when ``blank=True``.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

TEMPLATE_SUFFIX = ".template"
DOTFILES = {"gitignore": ".gitignore", "env": ".env"}

_EXAMPLE_START = "# >>> example"
_EXAMPLE_END = "# <<< example"
_BLANK_RE = re.compile(r"^(\s*)# blank:(?: (.*))?$")


def get_template_dir() -> Path:
    """Return the directory holding the project scaffold templates."""
    template_dir = Path(__file__).parent.parent / "templates" / "project_scaffold"
    if not template_dir.exists():
        raise RuntimeError(f"Template directory not found: {template_dir}")
    return template_dir


def _identifier(name: str) -> str:
    """Convert a project name into a lowercase Python-style identifier."""
    ident = re.sub(r"\W+", "_", name).strip("_").lower()
    if not ident or ident[0].isdigit():
        ident = f"project_{ident}"
    return ident


def output_relpath(template_relpath: Path) -> Path:
    """Map a template path (relative to the template dir) to its output path."""
    name = template_relpath.name[: -len(TEMPLATE_SUFFIX)]
    name = DOTFILES.get(name, name)
    return template_relpath.with_name(name)


def render_template(text: str, replacements: dict[str, str], blank: bool) -> str:
    """Apply placeholder substitution and example/blank processing to a template."""
    out_lines = []
    in_example = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped == _EXAMPLE_START:
            if in_example:
                raise ValueError("Nested '# >>> example' markers are not supported")
            in_example = True
            continue
        if stripped == _EXAMPLE_END:
            if not in_example:
                raise ValueError("'# <<< example' without matching start marker")
            in_example = False
            continue
        if in_example and blank:
            continue

        match = _BLANK_RE.match(line.rstrip("\n"))
        if match:
            if blank:
                indent, code = match.groups()
                out_lines.append(f"{indent}{code}\n" if code else "\n")
            continue

        out_lines.append(line)

    if in_example:
        raise ValueError("Unterminated '# >>> example' block")

    # Removing example blocks can leave runs of blank lines; cap them at two.
    rendered = re.sub(r"\n(?:[ \t]*\n){3,}", "\n\n\n", "".join(out_lines))
    if rendered.strip():
        rendered = rendered.rstrip() + "\n"
    for key, value in replacements.items():
        rendered = rendered.replace("{{" + key + "}}", value)
    return rendered


def scaffold_project(
    project_name: str,
    *,
    blank: bool = False,
    force: bool = False,
    parent_dir: Path | str | None = None,
) -> Path:
    """Create a new equilibrium project from the scaffold templates.

    Parameters
    ----------
    project_name : str
        Name of the project directory to create (``"."`` scaffolds into the
        current directory, which implies ``force``).
    blank : bool, default False
        Omit the example RBC model, leaving the structure with empty bodies.
    force : bool, default False
        Allow scaffolding into an existing directory. Existing files are never
        overwritten; they are reported as skipped.
    parent_dir : path-like, optional
        Directory in which to create the project (default: current directory).

    Returns
    -------
    Path
        The project directory.
    """
    parent = Path(parent_dir) if parent_dir is not None else Path.cwd()
    project_path = (parent / project_name).resolve()
    if project_name in (".", ""):
        force = True

    existed = project_path.exists()
    if existed and not force:
        print(
            f"Error: Directory '{project_name}' already exists "
            "(use --force to add missing scaffold files to it)"
        )
        sys.exit(1)

    display_name = project_path.name
    ident = _identifier(display_name)
    replacements = {
        "PROJECT_NAME": display_name,
        "PROJECT_SLUG": ident,
        "PROJECT_ENV": ident.upper(),
    }

    template_dir = get_template_dir()
    templates = sorted(
        p for p in template_dir.rglob(f"*{TEMPLATE_SUFFIX}") if p.is_file()
    )

    variant = "blank" if blank else "RBC example"
    print(f"Creating equilibrium project ({variant}): {display_name}")
    print(f"Location: {project_path}\n")

    created: list[Path] = []
    skipped: list[Path] = []
    try:
        project_path.mkdir(parents=True, exist_ok=True)
        for template_path in templates:
            rel_out = output_relpath(template_path.relative_to(template_dir))
            out_path = project_path / rel_out
            if out_path.exists():
                skipped.append(rel_out)
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            text = template_path.read_text(encoding="utf-8")
            out_path.write_text(
                render_template(text, replacements, blank), encoding="utf-8"
            )
            created.append(rel_out)
    except Exception as e:
        print(f"Error creating project: {e}")
        if not existed and project_path.exists():
            shutil.rmtree(project_path)
        else:
            for rel in created:
                (project_path / rel).unlink(missing_ok=True)
        sys.exit(1)

    for rel in created:
        print(f"  created  {rel}")
    for rel in skipped:
        print(f"  skipped  {rel} (already exists)")

    print()
    print("=" * 60)
    print("Project created.")
    print("=" * 60)
    print("\nNext steps:")
    if project_path != Path.cwd().resolve():
        print(f"  cd {project_name}")
    if blank:
        print("  edit model.py / parameters.py      # write your model")
        print("  make steady                         # solve the steady state")
    else:
        print("  make steady                         # solve the RBC steady state")
        print("  make irfs plots-irfs                # IRFs and their plots")
        print("  make deterministic plots            # transition paths + plots")
    print("  See README.md and AGENTS.md for the project layout and workflow.\n")

    return project_path
