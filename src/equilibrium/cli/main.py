"""Main CLI entry point for equilibrium."""

import argparse
import sys

from .scaffold import scaffold_project


def main(argv=None):
    """Main entry point for the equilibrium CLI."""
    parser = argparse.ArgumentParser(
        prog="equilibrium",
        description="Equilibrium: Dynamic general-equilibrium solver in JAX",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    init_parser = subparsers.add_parser(
        "init",
        help="Initialize a new equilibrium project",
        description=(
            "Create a new project with the standard layout (main.py, model.py, "
            "specifications.py, plotting scripts, Makefile, AGENTS.md). By "
            "default it contains a working RBC example."
        ),
    )
    init_parser.add_argument(
        "project_name",
        help="Directory to create ('.' scaffolds into the current directory)",
    )
    init_parser.add_argument(
        "--blank",
        action="store_true",
        help="Omit the RBC example; create the structure with empty bodies",
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="Allow an existing directory; existing files are never overwritten",
    )

    args = parser.parse_args(argv)

    if args.command == "init":
        scaffold_project(args.project_name, blank=args.blank, force=args.force)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
