"""Command registration and entry point for synth-plot."""

from __future__ import annotations

import typer

from .config import config_init, export, show, validate
from .diagnostics import audit, benchmark, evaluate, inspect, schema
from .diagnostics import benchmark_generator as benchmark_generator
from .generation import generate, sample
from .manifests import manifest_build, manifest_plan, manifest_select, manifest_verify
from .releases import fetch, rebuild_release, release_prep

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
config_app = typer.Typer(help="Inspect and write effective configuration.")
manifest_app = typer.Typer(help="Build and verify evaluation manifests.")

app.add_typer(config_app, name="config")
app.add_typer(manifest_app, name="manifest")

app.command()(generate)
app.command()(sample)
app.command()(schema)
app.command()(audit)
app.command(name="benchmark")(benchmark)
app.command(name="bench")(benchmark)
app.command(name="release-prep")(release_prep)
app.command()(fetch)
app.command(name="rebuild")(rebuild_release)
app.command()(inspect)
app.command()(evaluate)
manifest_app.command(name="plan")(manifest_plan)
manifest_app.command(name="build")(manifest_build)
manifest_app.command(name="verify")(manifest_verify)
manifest_app.command(name="select")(manifest_select)
config_app.command(name="init")(config_init)
config_app.command()(show)
config_app.command()(export)
config_app.command()(validate)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return its exit code.

    Args:
        argv: Arguments after the program name. Omit to use the process
            arguments.

    Returns:
        Zero on success or the command's error status.
    """
    try:
        app(args=argv, prog_name="synth-plot")
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    except (ValueError, OSError, ImportError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        return 2
    return 0
