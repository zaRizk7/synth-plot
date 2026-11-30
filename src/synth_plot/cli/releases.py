"""Commands to prepare, fetch, and rebuild dataset releases."""

from __future__ import annotations

from pathlib import Path

import typer

from ..config.loader import load_config
from .options import (
    ConfigPaths,
    OptionalNonnegativeIntOption,
    OptionalPathOption,
    OptionalTextListOption,
    PathOption,
    PositiveIntOption,
    Settings,
)


def release_prep(
    out: PathOption,
    lock: PathOption = Path("uv.lock"),
    subset: OptionalTextListOption = None,
    limit: OptionalNonnegativeIntOption = None,
    workers: PositiveIntOption = 1,
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Prepare and verify a release candidate on disk.

    Args:
        out: Path at which to write the result.
        lock: Path to the dependency lock file copied into the release.
        subset: Named evaluation reservation or selector.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        workers: Number of worker processes. Use one for serial execution.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
    """
    from ..release.build import prepare_release

    resolved = load_config(*(config or ()), settings=settings or ())
    key = prepare_release(
        resolved, out, lock=lock, selectors=subset or (), limit=limit, workers=workers
    )
    typer.echo(key.manifest_root)


def fetch(source: str, out: PathOption) -> None:
    """Fetch a release directory and verify its checksums.

    Args:
        source: Local release directory or HTTPS release URL.
        out: Path at which to write the result.
    """
    from ..release.fetch import fetch_release

    typer.echo(fetch_release(source, out).manifest_root)


def rebuild_release(
    key: PathOption,
    out: PathOption,
    reference: OptionalPathOption = None,
    subset: OptionalTextListOption = None,
    limit: OptionalNonnegativeIntOption = None,
    config: ConfigPaths = None,
    settings: Settings = None,
    workers: PositiveIntOption = 1,
) -> None:
    """Rebuild a manifest and compare it with a release key.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        out: Path at which to write the result.
        reference: Optional path to a manifest for comparison.
        subset: Named evaluation reservation or selector.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
        workers: Number of worker processes. Use one for serial execution.

    Raises:
        Exit: The regenerated data did not match the rebuild key.
    """
    from ..release.build import rebuild

    resolved = load_config(*(config or ()), settings=settings or ())
    canonical = rebuild(
        resolved,
        key,
        out,
        reference=reference,
        selectors=subset or (),
        limit=limit,
        workers=workers,
    )
    typer.echo("canonical" if canonical else "non-canonical")
    if not canonical:
        raise typer.Exit(1)
