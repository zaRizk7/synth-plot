"""Commands for frozen evaluation manifests."""

from __future__ import annotations

from pathlib import Path

import typer

from ..config.loader import load_config
from ..utils.serialization import pretty_json
from .types import (
    ConfigPaths,
    OptionalNonnegativeIntOption,
    OptionalTextListOption,
    PositiveIntOption,
    Settings,
    TextListOption,
)


def manifest_plan(
    subset: OptionalTextListOption = None,
    limit: OptionalNonnegativeIntOption = None,
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Check that the evaluation spec namespaces can meet their quotas.

    Args:
        subset: Named evaluation reservation or selector.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
    """
    from ..split.quotas import check_capacity

    resolved = load_config(*(config or ()), settings=settings or ())
    typer.echo(
        pretty_json(
            check_capacity(resolved, selectors=subset or (), limit=limit)
        ).decode()
    )


def manifest_build(
    output: Path,
    subset: OptionalTextListOption = None,
    limit: OptionalNonnegativeIntOption = None,
    config: ConfigPaths = None,
    settings: Settings = None,
    workers: PositiveIntOption = 1,
) -> None:
    """Write a new manifest for selected evaluation subsets.

    Args:
        output: Path at which to write the result.
        subset: Named evaluation reservation or selector.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
        workers: Number of worker processes. Use one for serial execution.
    """
    from ..split.manifest import build_manifest

    resolved = load_config(*(config or ()), settings=settings or ())
    result = build_manifest(
        resolved, output, selectors=subset or (), limit=limit, workers=workers
    )
    typer.echo(result.merkle_root)


def manifest_verify(
    path: Path,
    regenerate: bool = False,
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Verify the records and optionally reproduce each sample.

    Args:
        path: Path to the manifest JSON file.
        regenerate: Resolve each manifest record again when true.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
    """
    from ..split.manifest import verify_manifest

    resolved = (
        load_config(*(config or ()), settings=settings or ()) if regenerate else None
    )
    typer.echo(verify_manifest(path, config=resolved).merkle_root)


def manifest_select(
    source: Path,
    output: Path,
    subset: TextListOption,
) -> None:
    """Write a subset of an existing manifest.

    Args:
        source: Path to the source manifest JSON file.
        output: Path at which to write the result.
        subset: Named evaluation reservation or selector.
    """
    from ..split.manifest import select_manifest

    typer.echo(select_manifest(source, output, subset).merkle_root)
