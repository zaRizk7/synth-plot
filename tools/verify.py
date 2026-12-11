"""Run the same verification checks on local and hosted environments.

Use the Poe verify task with core, metrics, torch, or all to select the
verification environment.
"""

from __future__ import annotations

import ast
import io
import json
import os
import re
import subprocess
import sys
import tokenize
import tomllib
from collections.abc import Iterator
from importlib import import_module
from importlib.metadata import packages_distributions
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import typer
from msgspec.json import decode as decode_json

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = tomllib.loads(
    (ROOT / "configs/development/benchmarks.toml").read_text(encoding="utf-8")
)
STATEMENT_THRESHOLD = BENCHMARKS["gate"]["statement_coverage_percent"]
# The core gate cannot import the torch layer; the full gate measures it.
CORE_OMIT = ("synth_plot/torch",)
_EXTRA_IMPORTS = {"metrics": ("scipy", "skimage"), "torch": ("torch",)}
# British spellings that prose writes the American way. Each stem takes only the
# endings listed, so "realistic", "analyses", and "exercise" stay clean.
_BRITISH = re.compile(
    r"\b(?:centre[sd]?|centring|colour(?:s|ed|ing|ful)?|behaviour(?:s|al)?"
    r"|neighbour(?:s|ing|hoods?)?|labell(?:ed|ing|er)|modell(?:ed|ing|er)"
    r"|analysed|analysing|analyse|licence[sd]?|defence|programmes?|artefacts?"
    r"|whilst|amongst"
    r"|(?:initial|normal|serial|optim|recogn|organ|summar|minim|maxim|visual"
    r"|custom|real|standard|categor|util|character|priorit|final|random|vector"
    r"|parameter|raster|quant|discret|regular|local|special|general|synchron"
    r"|author|penal|digit)is(?:e|ed|es|ing|ation|ations))\b",
    re.IGNORECASE,
)
_PROSE_FILES = (
    "README.md",
    "CONTRIBUTING.md",
    "docs/**/*.md",
    "schemas/*.md",
    ".agents/**/*.md",
    "notebooks/*.md",
    "configs/**/*.toml",
)
_PYTHON_ROOTS = ("src", "tests", "tools")


def command(*args: str, env: dict[str, str] | None = None) -> None:
    """Run a verification command in the repository and propagate failures.

    Args:
        env: Environment for the subprocess. Omit to inherit the current
            environment.
        *args: Positional arguments passed to the underlying command or
            constructor.
    """
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True, env=env)


def layering(root: Path) -> set[str]:
    """Check import and type alias ownership and return the external modules.

    Args:
        root: Root directory of the source tree, archive, or release.

    Returns:
        The set of top-level imports observed under the source root.

    Raises:
        ValueError: An import crosses a restricted layer boundary, or a `type`
            alias is declared outside a `types.py` module.
    """
    imports = set()
    for path in sorted(root.rglob("*.py")):
        owner = path.relative_to(root).parts[0].removesuffix(".py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.TypeAlias) and path.name != "types.py":
                raise ValueError(
                    f"Type alias {node.name.id} in {path}:{node.lineno} belongs "
                    "in the package's types.py"
                )
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules = [node.module]
            else:
                continue
            for name in modules:
                module = name.split(".", 1)[0]
                imports.add(module)
                if (
                    module == "synth_plot"
                    or (module == "matplotlib" and owner != "render")
                    or (module == "torch" and owner != "torch")
                ):
                    raise ValueError(
                        f"Layer boundary for {name} in {path}:{node.lineno}"
                    )
    return imports


def _python_prose(path: Path) -> Iterator[tuple[int, str]]:
    """Read the string constants and comments of a Python file as prose lines.

    Args:
        path: Python source file.

    Yields:
        The line number and text of each line of prose.
    """
    source = path.read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for number, text in enumerate(node.value.splitlines()):
                yield node.lineno + number, text
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0], token.string


def _prose(root: Path) -> Iterator[tuple[Path, int, str]]:
    """Read the prose of the repository: Python text, guides, and notebooks.

    Identifiers are not prose, so a variable name is left alone. This file
    spells the words it rejects, so it is not read.

    Args:
        root: Repository root.

    Yields:
        The file, line number, and text of each line of prose.
    """
    this = Path(__file__).resolve()
    for folder in _PYTHON_ROOTS:
        for path in sorted((root / folder).rglob("*.py")):
            if path != this:
                yield from (
                    (path, number, text) for number, text in _python_prose(path)
                )
    for pattern in _PROSE_FILES:
        for path in sorted(root.glob(pattern)):
            lines = path.read_text(encoding="utf-8").splitlines()
            yield from ((path, number, text) for number, text in enumerate(lines, 1))
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            lines = "".join(cell["source"]).splitlines()
            yield from ((path, number, text) for number, text in enumerate(lines, 1))


def spelling(root: Path) -> None:
    """Reject British spellings in prose.

    It reads the docstrings, string constants, and comments of the Python files
    under `src`, `tests`, and `tools`, the Markdown and TOML guides, and the
    notebook cells.

    Args:
        root: Repository root.

    Raises:
        ValueError: A prose line holds a British spelling. The message lists
            each file, line, and word.
    """
    found = [
        f"{path.relative_to(root).as_posix()}:{number}: {word[0]}"
        for path, number, text in _prose(root)
        for word in _BRITISH.finditer(text)
    ]
    if found:
        raise ValueError("Write American English. " + ", ".join(found))


def check_project_references(imports: set[str]) -> None:
    """Check installed runtime declarations and test fixture references.

    Args:
        imports: Top-level import names observed in the source.

    Raises:
        ValueError: A declared dependency or fixture is unused.
    """
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    packages = packages_distributions()

    def normalize(name: str) -> str:
        """Normalize a Python distribution name for comparison.

        Returns:
            The dependency name with lowercase letters and normalized
            separators.
        """
        return re.sub(r"[-_.]+", "-", name.lower())

    available = {normalize(name) for names in packages.values() for name in names}
    used = {normalize(name) for module in imports for name in packages.get(module, [])}
    requirements = project["dependencies"] + [
        item
        for name, items in project.get("optional-dependencies", {}).items()
        if name != "all"
        for item in items
    ]
    for requirement in requirements:
        matched = re.match(r"^[A-Za-z0-9_.-]+", requirement)
        if (
            matched
            and (name := normalize(matched[0])) in available
            and name not in used
        ):
            raise ValueError(f"Unused runtime dependency {name}")
    source = "\n".join(
        path.read_text(encoding="utf-8") for path in (ROOT / "tests").glob("*.py")
    )
    for path in (ROOT / "tests/fixtures").iterdir():
        if path.is_file() and path.name not in source:
            raise ValueError(f"Unused test fixture {path.name}")


def coverage_report(path: Path, *, omit: tuple[str, ...] = ()) -> None:
    """Check the coverage report and print statement and branch percentages.

    Args:
        path: Path to the JSON report produced by coverage.
        omit: Package paths, such as `synth_plot/torch`, whose files the
            environment cannot import and the totals leave out.

    Raises:
        ValueError: Coverage does not meet the statement and branch-reporting
            gate.
    """
    report = decode_json(path.read_bytes())
    totals = report["totals"]
    if omit:
        kept = [
            item["summary"]
            for name, item in report["files"].items()
            if not any(f"{package}/" in Path(name).as_posix() for package in omit)
        ]
        counts = ("covered_lines", "num_statements", "covered_branches", "num_branches")
        totals = {key: sum(item[key] for item in kept) for key in counts}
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
    """Check locked dependencies for vulnerabilities in the selected environment.

    Args:
        mode: Dependency environment to verify.
        temporary: Temporary directory available for the check's intermediate
            files.
    """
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


def _validate_environment(mode: str) -> None:
    """Check that the requested verification dependencies are in use."""
    if mode == "core":
        present = [
            module
            for modules in _EXTRA_IMPORTS.values()
            for module in modules
            if find_spec(module) is not None
        ]
        if present:
            raise ValueError(
                f"Verification mode core contains {', '.join(present)}. Run uv sync --locked"
            )
    for extra, modules in _EXTRA_IMPORTS.items():
        if mode in (extra, "all"):
            for module in modules:
                try:
                    import_module(module)
                except ImportError as exc:
                    raise ImportError(
                        f"Verification mode {mode} requires {module}. Run uv sync --locked --extra {mode}"
                    ) from exc


def verify(mode: str) -> None:
    """Run the prescribed tests and checks for one dependency environment.

    Args:
        mode: Dependency environment to verify.

    Raises:
        ImportError: An optional dependency required by the mode cannot load.
        ValueError: The core environment contains an optional dependency.
    """
    _validate_environment(mode)
    command("uv", "lock", "--check")
    with TemporaryDirectory(prefix="synth-plot-verify-") as directory:
        temporary = Path(directory)
        if mode in ("core", "all"):
            command(sys.executable, "-m", "ruff", "format", "--check", ".")
            command(sys.executable, "-m", "ruff", "check", ".")
            imports = layering(ROOT / "src/synth_plot")
            spelling(ROOT)
            check_project_references(imports)
            command(sys.executable, "-m", "bandit", "-q", "-r", "src")
        if mode == "all":
            command(sys.executable, "-m", "mypy")
            command(sys.executable, "tools/commit_rules.py", "history")
        if mode in ("core", "all"):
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
            coverage_report(report, omit=CORE_OMIT if mode == "core" else ())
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


def main(
    mode: Literal["core", "metrics", "torch", "all"] = typer.Argument("all"),
) -> None:
    """Verify one dependency environment.

    Args:
        mode: Dependency environment to verify.
    """
    verify(mode)


if __name__ == "__main__":
    typer.run(main)
