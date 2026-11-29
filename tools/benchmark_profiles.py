"""Measure declared workloads and process memory on POSIX hosts."""

from __future__ import annotations

import os
import platform
import resource
import subprocess
import tomllib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Annotated

import msgspec
import typer

from synth_plot import Generator, Profile, SplitSpace
from synth_plot.serialization import pretty_json
from synth_plot.storage import RENDERER

ROOT = Path(__file__).resolve().parents[1]
WORK = tomllib.loads(
    (ROOT / "configs/development/benchmarks.toml").read_text(encoding="utf-8")
)["measurements"]
LEAN = Profile(targets=("points",))
SEGMENTATION = Profile(
    points=True, anatomy=False, mathematics=False, fields=False, landmarks=False
)
DENSE = msgspec.structs.replace(SEGMENTATION, fields=True)


def generator(size: tuple[int, int], instances: int, profile: Profile) -> Generator:
    return Generator(
        WORK["seed"],
        space=SplitSpace(sizes=(size,), instances=(instances, instances)),
        profile=profile,
    )


def peak_mib() -> float:
    units = 1024**2 if platform.system() == "Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units


def latency(job: tuple[tuple[int, int], int, Profile, int]) -> dict[str, object]:
    size, instances, profile, count = job
    source = generator(size, instances, profile)
    warmup = WORK["warmup"]
    for index in range(warmup):
        source[index]
    timings = []
    for index in range(warmup, count + warmup):
        start = perf_counter()
        source[index]
        timings.append(perf_counter() - start)
    return {
        "size": size,
        "series": instances,
        "samples": count,
        "median_ms": 1000 * median(timings),
        "peak_mib": peak_mib(),
    }


def draw(args: tuple[Generator, int]) -> float:
    source, index = args
    source[index]
    return peak_mib()


def resident_mib() -> float:
    """Read current resident memory instead of the process high-water mark."""
    rss = subprocess.check_output(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True
    )
    return int(rss.strip()) / 1024


def drift(count: int) -> dict[str, object]:
    source = generator(tuple(WORK["canvas"]), 1, LEAN)
    warmup = WORK["drift_warmup"]
    for index in range(warmup):
        source[index]
    first = resident_mib()
    checkpoints = []
    for index in range(count):
        source[index + warmup]
        if (index + 1) % 500 == 0:
            checkpoints.append([index + 1, resident_mib()])
            print(f"Measured {index + 1} drift samples", flush=True)
    final = resident_mib()
    return {
        "samples": count,
        "warmup": warmup,
        "start_mib": first,
        "end_mib": final,
        "rss_growth_percent": 100 * (final - first) / first,
        "peak_mib": peak_mib(),
        "checkpoints": checkpoints,
    }


def timed_scaling(count: int) -> list[dict[str, float]]:
    source = generator(tuple(WORK["canvas"]), 1, LEAN)
    results = []
    baseline = 0.0
    for workers in WORK["workers"]:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            list(pool.map(draw, ((source, index) for index in range(2 * workers))))
            start = perf_counter()
            peaks = list(
                pool.map(
                    draw, ((source, index + 2 * workers) for index in range(count))
                )
            )
            elapsed = perf_counter() - start
        if not baseline:
            baseline = elapsed
        results.append(
            {
                "workers": workers,
                "samples_per_second": count / elapsed,
                "relative_efficiency": baseline / (workers * elapsed),
                "peak_worker_mib": max(peaks),
            }
        )
    return results


def main(
    out: Annotated[Path, typer.Option()],
    count: Annotated[int, typer.Option(min=1)] = WORK["count"],
    drift_count: Annotated[int, typer.Option(min=0)] = 0,
    scaling_count: Annotated[int, typer.Option(min=0)] = 0,
    full: Annotated[bool, typer.Option("--full")] = False,
    drift_only: Annotated[bool, typer.Option("--drift-only")] = False,
) -> None:
    context = get_context("spawn")
    cases = [
        (name, tuple(WORK["canvas"]), count, profile)
        for count in WORK["series"]
        for name, profile in (
            ("lean", LEAN),
            ("segmentation", SEGMENTATION),
            ("dense", DENSE),
        )
    ]
    cases.append(("lean", tuple(WORK["large_canvas"]), 1, LEAN))
    result: dict[str, object] = {"renderer": RENDERER, "warmup": WORK["warmup"]}
    timings = []
    for name, size, series, profile in [] if drift_only else cases:
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
            measurement = pool.submit(latency, (size, series, profile, count)).result()
        timings.append({"profile": name, **measurement})
    if timings:
        result["latency"] = timings
    drift_count = drift_count or (WORK["drift_count"] if full or drift_only else 0)
    scaling_count = scaling_count or (128 if full else 0)
    if scaling_count:
        result["scaling"] = timed_scaling(scaling_count)
    if drift_count:
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
            result["drift"] = pool.submit(drift, drift_count).result()
    out.write_bytes(pretty_json(result) + b"\n")


if __name__ == "__main__":
    typer.run(main)
