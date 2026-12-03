"""Commands for sample replay and dataset generation."""

from __future__ import annotations

from pathlib import Path

from typer import BadParameter

from ..config.loader import load_config
from ..spec.replay import make_sample
from ..storage.bundles import write_dataset, write_sample_files
from .types import (
    ArchiveFormat,
    ConfigPaths,
    NonnegativeIntOption,
    OptionalNonnegativeIntOption,
    OptionalTextOption,
    PathOption,
    PositiveIntOption,
    Settings,
)


def generate(
    output: Path,
    seed: OptionalTextOption = None,
    count: OptionalNonnegativeIntOption = None,
    workers: int = 1,
    archive_format: ArchiveFormat = "zip",
    shard_size: PositiveIntOption = 64,
    subset: str | None = None,
    split: str = "train",
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Write or resume an offline split.

    Args:
        output: Path at which to write the result.
        seed: Root seed string.
        count: Number of samples or observations to process.
        workers: Number of worker processes. Use one for serial execution.
        archive_format: Archive layout to write.
        shard_size: Maximum sample count per shard.
        subset: Named evaluation reservation or selector.
        split: Name of the generation or evaluation split.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
    """
    resolved = load_config(*(config or ()), settings=settings or ())
    if resolved.dataset is None and seed is None:
        raise BadParameter(
            "Specify --seed when dataset settings are absent", param_hint="--seed"
        )
    if count is None:
        if resolved.dataset is None:
            raise BadParameter(
                "Specify --count when dataset settings are absent", param_hint="--count"
            )
        count = resolved.dataset.count
    source = resolved.generator(seed=seed, split=split, subset=subset)
    if archive_format == "zip":
        write_dataset(source, output, count, workers=workers)
    else:
        from ..storage.shards.writer import write_shards

        write_shards(
            source,
            output,
            count,
            workers=workers,
            shard_size=shard_size,
            spec_only=archive_format == "spec",
        )


def sample(
    index: NonnegativeIntOption,
    out: PathOption,
    seed: OptionalTextOption = None,
    split: str = "train",
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Write one chart and its resolved specification.

    Args:
        index: Zero-based sample index.
        out: Path at which to write the result.
        seed: Root seed string. Omit to use the loaded config seed.
        split: Name of the generation or evaluation split.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
    """
    source = load_config(*(config or ()), settings=settings or ()).generator(
        seed=seed, split=split
    )
    spec = source.spec(index)
    write_sample_files(
        out,
        spec,
        make_sample(spec, profile=source.profile, font_assets=source.font_assets),
    )
