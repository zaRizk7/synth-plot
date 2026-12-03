"""Commands for inspection, benchmarking, and evaluation."""

from __future__ import annotations

import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter

import typer
from msgspec.json import schema as json_schema
from msgspec.structs import replace

from ..config.loader import load_config
from ..dataset import Generator
from ..fields import select_fields
from ..spec.records import SampleSpec
from ..storage.archive import audit_splits
from ..utils.serialization import pretty_json
from .types import (
    ConfigPaths,
    Count,
    OptionalPositiveIntOption,
    PathOption,
    PositiveIntOption,
    Seed,
    Settings,
)


def benchmark_generator(generator: Generator, count: int) -> dict[str, float | int]:
    """Measure elapsed generation time and traced allocation for a warmed generator.

    Args:
        generator: Source that resolves and renders charts by sample index.
        count: Number of samples or observations to process.

    Returns:
        Dictionary with the count, median seconds, throughput, and peak traced
        bytes.

    Raises:
        ValueError: The requested count is less than one.
    """
    if count < 1:
        raise ValueError("Benchmark count must be positive")
    generator[0]
    timings = []
    for index in range(count):
        start = perf_counter()
        generator[index]
        timings.append(perf_counter() - start)
    tracemalloc.start()
    try:
        generator[0]
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "count": count,
        "median_seconds": median(timings),
        "samples_per_second": count / sum(timings),
        "traced_peak_bytes": peak,
    }


def schema() -> None:
    """Print the JSON Schema for a resolved sample specification."""
    typer.echo(pretty_json(json_schema(SampleSpec), sort_keys=True).decode())


def audit(
    archives: list[Path], config: ConfigPaths = None, settings: Settings = None
) -> None:
    """Find duplicate samples across archives.

    Args:
        archives: Archive directories to compare.
        config: Ordered overlays with custom font files in the drawing settings.
        settings: Ordered dotted key=value overrides applied after the files.

    Raises:
        Exit: The audit found repeated content or provenance across archives.
    """
    resolved = load_config(*(config or ()), settings=settings or ())
    findings = audit_splits(
        archives,
        font_assets=lambda split: (
            resolved.splits.get(split, resolved.space).drawing.font_files
        ),
    )
    typer.echo(pretty_json(findings).decode())
    if findings:
        raise typer.Exit(1)


def benchmark(
    seed: Seed,
    count: Count,
    split: str = "train",
    config: ConfigPaths = None,
    settings: Settings = None,
    max_median_seconds: float | None = None,
    max_traced_bytes: int | None = None,
) -> None:
    """Measure sample generation.

    Args:
        seed: Root seed string.
        count: Number of samples or observations to process.
        split: Name of the generation or evaluation split.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
        max_median_seconds: Maximum allowed median latency in seconds.
        max_traced_bytes: Maximum allowed allocation peak measured by
            tracemalloc.

    Raises:
        Exit: A measured value exceeded a configured limit.
    """
    source = load_config(*(config or ()), settings=settings or ()).generator(
        seed=seed, split=split
    )
    result = benchmark_generator(source, count)
    typer.echo(pretty_json(result).decode())
    if (
        max_median_seconds is not None and result["median_seconds"] > max_median_seconds
    ) or (
        max_traced_bytes is not None and result["traced_peak_bytes"] > max_traced_bytes
    ):
        raise typer.Exit(1)


def inspect(
    archive: Path,
    out: PathOption,
    limit: PositiveIntOption = 12,
    style: str | None = None,
    split: str | None = None,
    difficulty: int | None = None,
    reason: str | None = None,
) -> None:
    """Write an inspection gallery with image-space overlays.

    Args:
        archive: Path or open archive object to read.
        out: Path at which to write the result.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        style: Plot style name or filter.
        split: Name of the generation or evaluation split.
        difficulty: Filter on the calibrated difficulty level when supplied.
        reason: Rejection reason to include in the inspection filter when
            supplied.
    """
    from ..dataset import Dataset
    from .inspection import inspect_samples

    data = Dataset.offline(archive)
    typer.echo(
        inspect_samples(
            (data[index] for index in range(len(data))),
            out,
            limit=limit,
            style=style,
            split=split,
            difficulty=difficulty,
            reason=reason,
        )
    )


def evaluate(
    out: PathOption,
    config: ConfigPaths = None,
    settings: Settings = None,
    count: OptionalPositiveIntOption = None,
    full: bool = False,
    interactions: bool = False,
    scenarios: bool = False,
    workers: PositiveIntOption = 1,
) -> None:
    """Measure paired corruption severity on the frozen test ID namespace.

    Args:
        out: Path at which to write the result.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
        count: Number of samples or observations to process.
        full: Run the configured full workload when true.
        interactions: Include two-factor corruption interactions when true.
        scenarios: Include named capture scenarios when requested.
        workers: Number of worker processes. Use one for serial execution.
    """
    from ..eval.robustness import robustness_report

    resolved = load_config(*(config or ()), settings=settings or ())
    source = resolved.generator(split="test", subset="test/id")
    requested, _ = select_fields(source.profile)
    if "binary" not in requested:
        profile = replace(
            source.profile, targets=tuple(sorted(requested | {"binary"})), tiers=None
        )
        source = replace(source, profile=profile)
    report = robustness_report(
        source,
        count=count or (1000 if full else 500),
        interactions=interactions,
        scenarios=scenarios,
        workers=workers,
    )
    with out.open("xb") as stream:
        stream.write(pretty_json(report))
