"""Command-line entry points for dataset generation, audits, and timing."""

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


def benchmark_generator(generator: Generator, count: int) -> dict[str, float | int]:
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


app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
config_app = typer.Typer(help="Inspect and write effective configuration.")
app.add_typer(config_app, name="config")
manifest_app = typer.Typer(help="Build and verify evaluation manifests.")
app.add_typer(manifest_app, name="manifest")

ConfigPaths = Annotated[
    list[Path] | None, typer.Option("--config", help="Apply a TOML or JSON overlay.")
]
Settings = Annotated[
    list[str] | None, typer.Option("--set", help="Override a setting with key=value.")
]
Seed = Annotated[str, typer.Option(help="Root seed.")]
Count = Annotated[int, typer.Option(help="Number of samples.")]


@app.command()
def generate(
    output: Path,
    seed: Seed,
    count: Count,
    workers: int = 1,
    archive_format: Annotated[
        Literal["zip", "shard", "spec"], typer.Option("--format")
    ] = "zip",
    shard_size: Annotated[int, typer.Option(min=1)] = 64,
    subset: str | None = None,
    split: str = "train",
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Write or resume an offline split."""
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
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Write one chart and its resolved specification."""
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
    """Find duplicate samples across archives."""
    findings = audit_splits(archives)
    typer.echo(pretty_json(findings).decode())
    if findings:
        raise typer.Exit(1)


@app.command(name="bench")
@app.command(name="benchmark")
def benchmark(
    seed: Seed,
    count: Count,
    split: str = "train",
    config: ConfigPaths = None,
    settings: Settings = None,
    max_median_seconds: float | None = None,
    max_traced_bytes: int | None = None,
) -> None:
    """Measure sample generation."""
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
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Prepare and verify a release candidate on disk."""
    from .release import prepare_release

    resolved = load_config(*(config or ()), settings=settings or ())
    key = prepare_release(
        resolved, out, lock=lock, selectors=subset or (), limit=limit, workers=workers
    )
    typer.echo(key.manifest_root)


@app.command()
def fetch(source: str, out: Annotated[Path, typer.Option()]) -> None:
    """Fetch a release directory and verify its checksums."""
    from .release import fetch_release

    typer.echo(fetch_release(source, out).manifest_root)


@app.command(name="rebuild")
def rebuild_release(
    key: Annotated[Path, typer.Option()],
    out: Annotated[Path, typer.Option()],
    reference: Annotated[Path | None, typer.Option()] = None,
    subset: Annotated[list[str] | None, typer.Option()] = None,
    limit: Annotated[int | None, typer.Option(min=0)] = None,
    config: ConfigPaths = None,
    settings: Settings = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
) -> None:
    """Rebuild a manifest and compare it with a release key."""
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
    """Write an inspection gallery with image-space overlays."""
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
    config: ConfigPaths = None,
    settings: Settings = None,
    count: Annotated[int | None, typer.Option(min=1)] = None,
    full: bool = False,
    interactions: bool = False,
    scenarios: bool = False,
    workers: Annotated[int, typer.Option(min=1)] = 1,
) -> None:
    """Measure paired corruption severity on the frozen test ID namespace."""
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
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Check that the evaluation spec namespaces can meet their quotas."""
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
    config: ConfigPaths = None,
    settings: Settings = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
) -> None:
    """Write a new manifest for selected evaluation subsets."""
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
    config: ConfigPaths = None,
    settings: Settings = None,
) -> None:
    """Verify the records and optionally reproduce each sample."""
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
    """Write a subset of an existing manifest."""
    from .split.manifest import select_manifest

    typer.echo(select_manifest(source, output, subset).merkle_root)


@config_app.command(name="init")
def config_init(output: Path) -> None:
    """Create an editable TOML file with the default generation settings."""
    write_starter(output)


@config_app.command()
def show(config: ConfigPaths = None, settings: Settings = None) -> None:
    """Show the effective config as JSON."""
    resolved = load_config(*(config or ()), settings=settings or ())
    typer.echo(pretty_json(resolved.document(), sort_keys=True).decode())


@config_app.command()
def export(output: Path, config: ConfigPaths = None, settings: Settings = None) -> None:
    """Write the effective config to a new JSON file."""
    if output.suffix.lower() != ".json":
        raise ValueError("The config export path must end in .json")
    resolved = load_config(*(config or ()), settings=settings or ())
    write_json(output, resolved.document(), sort_keys=True)


@config_app.command()
def validate(config: ConfigPaths = None, settings: Settings = None) -> None:
    """Validate settings and sampling rules."""
    resolved = load_config(*(config or ()), settings=settings or ())
    for split in resolved.splits or ("train",):
        resolved.generator(seed="", split=split)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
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
