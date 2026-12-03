"""Reusable Typer option annotations for the CLI and project tools.

Typer reads option metadata from each runtime Annotated object.
"""

from pathlib import Path
from typing import Annotated, Literal

from typer import Option

ConfigPaths = Annotated[
    list[Path] | None, Option("--config", help="Apply a TOML or JSON overlay.")
]
Settings = Annotated[
    list[str] | None, Option("--set", help="Override a setting with key=value.")
]
Seed = Annotated[str, Option(help="Root seed.")]
Count = Annotated[int, Option(help="Number of samples.")]
ArchiveFormat = Annotated[Literal["zip", "shard", "spec"], Option("--format")]

PathOption = Annotated[Path, Option()]
OptionalPathOption = Annotated[Path | None, Option()]
TextListOption = Annotated[list[str], Option()]
OptionalTextListOption = Annotated[list[str] | None, Option()]
OptionalTextOption = Annotated[str | None, Option()]
PositiveIntOption = Annotated[int, Option(min=1)]
OptionalPositiveIntOption = Annotated[int | None, Option(min=1)]
NonnegativeIntOption = Annotated[int, Option(min=0)]
OptionalNonnegativeIntOption = Annotated[int | None, Option(min=0)]
