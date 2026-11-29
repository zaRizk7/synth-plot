"""Command-line entry points for dataset generation, audits, and timing."""

from __future__ import annotations

import argparse
import json
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter

from .config import load_config
from .dataset import Generator
from .storage import audit_splits, write_dataset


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="synth-plot")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="Write or resume an offline split")
    generate.add_argument("output", type=Path)
    generate.add_argument("--workers", type=int, default=1)
    audit = sub.add_parser("audit", help="Find duplicate samples across archives")
    audit.add_argument("archives", nargs="+", type=Path)
    benchmark = sub.add_parser("benchmark", help="Measure sample generation")
    for command in (generate, benchmark):
        command.add_argument("--count", type=int, required=True)
        command.add_argument("--seed", required=True)
        command.add_argument("--split", default="train")
        command.add_argument("--config", type=Path, action="append", default=[])
    benchmark.add_argument("--max-median-seconds", type=float)
    benchmark.add_argument("--max-traced-bytes", type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            findings = audit_splits(args.archives)
            print(json.dumps(findings, indent=2))
            return int(bool(findings))
        generator = load_config(*args.config).generator(
            seed=args.seed, split=args.split
        )
        if args.command == "generate":
            write_dataset(generator, args.output, args.count, workers=args.workers)
        else:
            result = benchmark_generator(generator, args.count)
            print(json.dumps(result, indent=2))
            return int(
                (
                    args.max_median_seconds is not None
                    and result["median_seconds"] > args.max_median_seconds
                )
                or (
                    args.max_traced_bytes is not None
                    and result["traced_peak_bytes"] > args.max_traced_bytes
                )
            )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
