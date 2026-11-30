"""Command-line entry points for dataset generation, audits, and timing.

Run synth-plot to generate data, initialize workspace settings, prepare
manifests, and verify local release artifacts.
"""

from __future__ import annotations

import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Annotated, Literal

import msgspec
import typer

from .config import load_config, write_starter
from .dataset import Generator
from .serialization import pretty_json, write_json
from .spec import SampleSpec, make_sample
from .storage import audit_splits, write_dataset, write_sample_files

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
config_app = typer.Typer(help="Inspect and write effective configuration.")
app.add_typer(config_app, name="config")
manifest_app = typer.Typer(help="Build and verify evaluation manifests.")
app.add_typer(manifest_app, name="manifest")

CONFIG_OPTION = typer.Option("--config", help="Apply a TOML or JSON overlay.")
SET_OPTION = typer.Option("--set", help="Override a setting with key=value.")
SEED_OPTION = typer.Option(help="Root seed.")
COUNT_OPTION = typer.Option(help="Number of samples.")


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


@app.command()
def generate(
    output: Path,
    seed: Annotated[str, SEED_OPTION],
    count: Annotated[int, COUNT_OPTION],
    workers: int = 1,
    archive_format: Annotated[
        Literal["zip", "shard", "spec"], typer.Option("--format")
    ] = "zip",
    shard_size: Annotated[int, typer.Option(min=1)] = 64,
    subset: str | None = None,
    split: str = "train",
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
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
    source = load_config(*(config or ()), settings=settings or ()).generator(
        seed=seed,
        split=split,
        subset=subset,
    )
    if archive_format == "zip":
        write_dataset(source, output, count, workers=workers)
    else:
        from .shards.writer import write_shards

        write_shards(
            source,
            output,
            count,
            workers=workers,
            shard_size=shard_size,
            spec_only=archive_format == "spec",
        )


@app.command()
def sample(
    index: Annotated[int, typer.Option(min=0)],
    out: Annotated[Path, typer.Option()],
    seed: Annotated[str | None, typer.Option()] = None,
    split: str = "train",
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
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
        make_sample(
            spec, profile=source.profile, font_assets=source.space.drawing.font_files
        ),
    )


@app.command()
def schema() -> None:
    """Print the JSON Schema for a resolved sample specification."""
    typer.echo(pretty_json(msgspec.json.schema(SampleSpec), sort_keys=True).decode())


@app.command()
def audit(archives: list[Path]) -> None:
    """Find duplicate samples across archives.

    Args:
        archives: Archive directories to compare.

    Raises:
        Exit: The audit found repeated content or provenance across archives.
    """
    findings = audit_splits(archives)
    typer.echo(pretty_json(findings).decode())
    if findings:
        raise typer.Exit(1)


@app.command(name="bench")
@app.command(name="benchmark")
def benchmark(
    seed: Annotated[str, SEED_OPTION],
    count: Annotated[int, COUNT_OPTION],
    split: str = "train",
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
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


@app.command(name="release-prep")
def release_prep(
    out: Annotated[Path, typer.Option()],
    lock: Annotated[Path, typer.Option()] = Path("uv.lock"),
    subset: Annotated[list[str] | None, typer.Option()] = None,
    limit: Annotated[int | None, typer.Option(min=0)] = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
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
    from .release import prepare_release

    resolved = load_config(*(config or ()), settings=settings or ())
    key = prepare_release(
        resolved, out, lock=lock, selectors=subset or (), limit=limit, workers=workers
    )
    typer.echo(key.manifest_root)


@app.command()
def fetch(source: str, out: Annotated[Path, typer.Option()]) -> None:
    """Fetch a release directory and verify its checksums.

    Args:
        source: Local release directory or HTTPS release URL.
        out: Path at which to write the result.
    """
    from .release import fetch_release

    typer.echo(fetch_release(source, out).manifest_root)


@app.command(name="rebuild")
def rebuild_release(
    key: Annotated[Path, typer.Option()],
    out: Annotated[Path, typer.Option()],
    reference: Annotated[Path | None, typer.Option()] = None,
    subset: Annotated[list[str] | None, typer.Option()] = None,
    limit: Annotated[int | None, typer.Option(min=0)] = None,
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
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
    from .release import rebuild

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


@app.command()
def inspect(
    archive: Path,
    out: Annotated[Path, typer.Option()],
    limit: Annotated[int, typer.Option(min=1)] = 12,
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
    from .dataset import Dataset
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


@app.command()
def evaluate(
    out: Annotated[Path, typer.Option()],
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
    count: Annotated[int | None, typer.Option(min=1)] = None,
    full: bool = False,
    interactions: bool = False,
    scenarios: bool = False,
    workers: Annotated[int, typer.Option(min=1)] = 1,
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
    from .eval import robustness_report

    resolved = load_config(*(config or ()), settings=settings or ())
    source = resolved.generator(split="test", subset="test/id")
    report = robustness_report(
        source,
        count=count or (1000 if full else 500),
        interactions=interactions,
        scenarios=scenarios,
        workers=workers,
    )
    with out.open("xb") as stream:
        stream.write(pretty_json(report))


@manifest_app.command(name="plan")
def manifest_plan(
    subset: Annotated[list[str] | None, typer.Option()] = None,
    limit: Annotated[int | None, typer.Option(min=0)] = None,
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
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
    from .split.quotas import check_capacity

    resolved = load_config(*(config or ()), settings=settings or ())
    typer.echo(
        pretty_json(
            check_capacity(resolved, selectors=subset or (), limit=limit)
        ).decode()
    )


@manifest_app.command(name="build")
def manifest_build(
    output: Path,
    subset: Annotated[list[str] | None, typer.Option()] = None,
    limit: Annotated[int | None, typer.Option(min=0)] = None,
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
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
    from .split.manifest import build_manifest

    resolved = load_config(*(config or ()), settings=settings or ())
    result = build_manifest(
        resolved, output, selectors=subset or (), limit=limit, workers=workers
    )
    typer.echo(result.merkle_root)


@manifest_app.command(name="verify")
def manifest_verify(
    path: Path,
    regenerate: bool = False,
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
) -> None:
    """Verify the records and optionally reproduce each sample.

    Args:
        path: Path to the manifest JSON file.
        regenerate: Resolve each manifest record again when true.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
    """
    from .split.manifest import verify_manifest

    resolved = (
        load_config(*(config or ()), settings=settings or ()) if regenerate else None
    )
    typer.echo(verify_manifest(path, config=resolved).merkle_root)


@manifest_app.command(name="select")
def manifest_select(
    source: Path,
    output: Path,
    subset: Annotated[list[str], typer.Option()],
) -> None:
    """Write a subset of an existing manifest.

    Args:
        source: Path to the source manifest JSON file.
        output: Path at which to write the result.
        subset: Named evaluation reservation or selector.
    """
    from .split.manifest import select_manifest

    typer.echo(select_manifest(source, output, subset).merkle_root)


@config_app.command(name="init")
def config_init(output: Path) -> None:
    """Create an editable TOML file with the default generation settings.

    Args:
        output: Path at which to write the result.

    Raises:
        ValueError: The output path does not have a .toml suffix.
        FileExistsError: The output file already exists.
    """
    write_starter(output)


@config_app.command()
def show(
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
) -> None:
    """Show the effective config as JSON.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        settings: Ordered dotted key=value overrides applied after the files.
    """
    resolved = load_config(*(config or ()), settings=settings or ())
    typer.echo(pretty_json(resolved.document(), sort_keys=True).decode())


@config_app.command()
def export(
    output: Path,
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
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


@config_app.command()
def validate(
    config: Annotated[list[Path] | None, CONFIG_OPTION] = None,
    settings: Annotated[list[str] | None, SET_OPTION] = None,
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


if __name__ == "__main__":
    raise SystemExit(main())
