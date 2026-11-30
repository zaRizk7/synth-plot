"""Commands for generation configuration."""

from __future__ import annotations

from pathlib import Path

import typer

from ..config.loader import load_config, write_starter
from ..utils.serialization import pretty_json, write_json
from .types import ConfigPaths, Settings


def config_init(output: Path) -> None:
    """Create an editable TOML file with the default generation settings.

    Args:
        output: Path at which to write the result.

    Raises:
        ValueError: The output path does not have a .toml suffix.
        FileExistsError: The output file already exists.
    """
    write_starter(output)


def show(
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Show the effective config as JSON.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
    """
    resolved = load_config(*(config or ()), settings=settings or ())
    typer.echo(pretty_json(resolved.document(), sort_keys=True).decode())


def export(
    output: Path,
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Write the effective config to a new JSON file.

    Args:
        output: Path at which to write the result.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.

    Raises:
        ValueError: The output path does not have a .json suffix.
        FileExistsError: The output file already exists.
    """
    if output.suffix.lower() != ".json":
        raise ValueError("The config export path must end in .json")
    resolved = load_config(*(config or ()), settings=settings or ())
    write_json(output, resolved.document(), sort_keys=True)


def validate(
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Validate settings and sampling rules.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
    """
    resolved = load_config(*(config or ()), settings=settings or ())
    for split in resolved.splits or ("train",):
        resolved.generator(seed="", split=split)
