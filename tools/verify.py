"""Run the same verification checks on local and hosted environments."""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = tomllib.loads(
    (ROOT / "configs/development/benchmarks.toml").read_text(encoding="utf-8")
)
STATEMENT_THRESHOLD = BENCHMARKS["gate"]["statement_coverage_percent"]


def command(*args: str, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True, env=env)


def layering(root: Path) -> None:
    """Check that optional runtime tools and the renderer have one owner."""
    for path in sorted(root.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            else:
                continue
            for name in modules:
                module = name.split(".", 1)[0]
                if (
                    module == "synth_plot"
                    or (module == "matplotlib" and path.stem != "render")
                    or (module == "torch" and path.stem != "torch")
                ):
                    raise ValueError(
                        f"Layer boundary for {name} in {path}:{node.lineno}"
                    )


def coverage_report(path: Path) -> None:
    totals = json.loads(path.read_text(encoding="utf-8"))["totals"]
    statements = 100 * totals["covered_lines"] / max(1, totals["num_statements"])
    branches = 100 * totals["covered_branches"] / max(1, totals["num_branches"])
    print(
        f"Statement coverage {statements:.2f}% | Branch coverage {branches:.2f}%",
        flush=True,
    )
    if statements < STATEMENT_THRESHOLD or not totals["num_branches"]:
        raise ValueError(
            "Coverage does not meet the statement and branch-reporting gate"
        )


def audit(mode: str, temporary: Path) -> None:
    exported = temporary / "requirements.txt"
    options = ("--extra", mode) if mode != "core" else ()
    use_upstream_names = mode in ("torch", "all")
    command(
        "uv",
        "export",
        "--locked",
        *options,
        "--no-emit-project",
        "--format",
        "requirements-txt",
        *("--no-hashes",) * use_upstream_names,
        "-o",
        str(exported),
        "-q",
    )
    if use_upstream_names:
        source = exported.read_text(encoding="utf-8")
        exported.write_text(
            "\n".join(
                line.replace("+cpu", "") if line.startswith("torch==") else line
                for line in source.splitlines()
            )
            + "\n",
            encoding="utf-8",
        )
    audit_mode = "--no-deps" if use_upstream_names else "--require-hashes"
    command(
        sys.executable,
        "-m",
        "pip_audit",
        "--strict",
        audit_mode,
        "--disable-pip",
        "-r",
        str(exported),
    )


def verify(mode: str) -> None:
    command("uv", "lock", "--check")
    with TemporaryDirectory(prefix="synth-plot-verify-") as directory:
        temporary = Path(directory)
        if mode in ("core", "all"):
            command(sys.executable, "-m", "ruff", "format", "--check", ".")
            command(sys.executable, "-m", "ruff", "check", ".")
            layering(ROOT / "src/synth_plot")
            command(sys.executable, "-m", "bandit", "-q", "-r", "src")
        if mode == "all":
            command(sys.executable, "-m", "mypy")
            command(sys.executable, "tools/commit_rules.py", "history")
        if mode == "core":
            report = temporary / "coverage.json"
            command(
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-W",
                "error",
                "--cov",
                "--cov-branch",
                f"--cov-report=json:{report}",
                env={**os.environ, "COVERAGE_FILE": str(temporary / "coverage-data")},
            )
            coverage_report(report)
        else:
            command(sys.executable, "-m", "pytest", "-q", "-W", "error")
        audit(mode, temporary)
        if mode in ("core", "all"):
            workload = BENCHMARKS["fixed_workload"]
            limits = BENCHMARKS["gate"]
            overrides = tuple(
                arg for setting in workload["settings"] for arg in ("--set", setting)
            )
            command(
                sys.executable,
                "-m",
                "synth_plot.cli",
                "benchmark",
                "--seed",
                workload["seed"],
                "--count",
                str(workload["count"]),
                *overrides,
                "--max-median-seconds",
                str(limits["median_seconds"]),
                "--max-traced-bytes",
                str(limits["traced_bytes"]),
            )
            command("uv", "build", "--no-sources", "--out-dir", str(temporary / "dist"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("core", "science", "torch", "all"), default="all", nargs="?"
    )
    verify(parser.parse_args().mode)


if __name__ == "__main__":
    main()
