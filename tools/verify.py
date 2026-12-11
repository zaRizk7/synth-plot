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
# Proper names kept verbatim wherever they appear in one line of prose, for
# example the name of an institution that uses a British spelling.
_PROPER_NAMES: tuple[str, ...] = ()
_MARKDOWN_FILES = (
    "README.md",
    "CONTRIBUTING.md",
    "docs/**/*.md",
    "schemas/*.md",
    ".agents/**/*.md",
    "notebooks/*.md",
)
_TOML_FILES = ("configs/**/*.toml",)
_PYTHON_ROOTS = ("src", "tests", "tools")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s")
# Text that is not prose: inline code, link and image destinations, reference
# definitions, and bare or bracketed URLs.
_NOT_PROSE = re.compile(
    r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)"
    r"|\]\([^)]*\)"
    r"|^\[[^\]\n]+\]:[ \t]*\S+"
    r"|\b[a-z][a-z0-9+.-]*://[^\s<>)\]]+",
    re.DOTALL | re.MULTILINE | re.IGNORECASE,
)
# A TOML string, with its escapes, is skipped so that a "#" inside it does not
# start a comment.
_TOML_TOKEN = re.compile(
    r'"""(?:\\.|[^\\])*?"""'
    r"|\'\'\'.*?\'\'\'"
    r'|"(?:\\.|[^"\\\n])*"'
    r"|\'[^\'\n]*\'"
    r"|(?P<comment>#[^\n]*)",
    re.DOTALL,
)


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


def _comments(source: str) -> list[tuple[int, str]]:
    """Read the `#` comments of Python source.

    Args:
        source: Python source, or a notebook cell that may hold magic lines.

    Returns:
        The line number and text of each comment.
    """
    try:
        return [
            (token.start[0], token.string)
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.COMMENT
        ]
    except (tokenize.TokenError, SyntaxError):
        lines = enumerate(source.splitlines(), 1)
        return [(n, line) for n, line in lines if line.lstrip().startswith("#")]


def _python_prose(source: str) -> Iterator[tuple[int, str]]:
    """Read the docstrings and comments of a Python file.

    Other string constants are data, so they are not read.

    Args:
        source: Python source text.

    Yields:
        The line number and text of each line of prose.
    """
    scopes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, scopes) and (doc := ast.get_docstring(node, clean=False)):
            first = node.body[0].lineno
            yield from ((first + n, text) for n, text in enumerate(doc.splitlines()))
    yield from _comments(source)


def _without_code_blocks(lines: list[str]) -> list[str]:
    """Blank the lines of fenced and indented Markdown code blocks.

    An indented line is code when it follows a blank line or other code and no
    list item is open, since it continues the text of a list item otherwise.

    Args:
        lines: Markdown lines.

    Returns:
        The lines with code lines emptied, so that line numbers stay valid.
    """
    kept: list[str] = []
    fence = ""
    paragraph = False
    in_list = False
    for line in lines:
        marker = _FENCE.match(line)
        indented = line.startswith(("    ", "\t"))
        if fence:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence):
                fence = ""
            code = True
        elif marker:
            fence = marker[1]
            code = True
        else:
            code = indented and not paragraph and not in_list
        kept.append("" if code else line)
        paragraph = bool(line.strip()) and not code
        if paragraph and not indented:
            in_list = bool(_LIST_ITEM.match(line))
    return kept


def _blank(match: re.Match[str]) -> str:
    """Replace a match with spaces, keeping its line breaks."""
    return re.sub(r"[^\n]", " ", match[0])


def _markdown_prose(text: str) -> Iterator[tuple[int, str]]:
    """Read the prose of Markdown: its text outside code, URLs, and destinations.

    Args:
        text: Markdown text.

    Yields:
        The line number and text of each line of prose.
    """
    body = "\n".join(_without_code_blocks(text.splitlines()))
    yield from enumerate(_NOT_PROSE.sub(_blank, body).splitlines(), 1)


def _toml_prose(text: str) -> Iterator[tuple[int, str]]:
    """Read the `#` comments of TOML text.

    Args:
        text: TOML text.

    Yields:
        The line number and text of each comment.
    """
    for match in _TOML_TOKEN.finditer(text):
        if match["comment"]:
            yield text.count("\n", 0, match.start()) + 1, match["comment"]


def _notebook_prose(path: Path) -> Iterator[tuple[int, str]]:
    """Read the Markdown cells and the code comments of a notebook.

    Args:
        path: Notebook file.

    Yields:
        The line number within its cell and text of each line of prose.
    """
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            yield from _markdown_prose(source)
        elif cell["cell_type"] == "code":
            yield from _comments(source)


def _prose(root: Path) -> Iterator[tuple[Path, int, str]]:
    """Read the prose of the repository.

    Prose is the docstrings and comments of Python files, the text of Markdown
    guides and notebook Markdown cells, the comments of notebook code cells,
    and the comments of TOML files. Identifiers, string values, code blocks,
    inline code, and link destinations are not prose.

    Args:
        root: Repository root.

    Yields:
        The file, line number, and text of each line of prose.
    """
    for folder in _PYTHON_ROOTS:
        for path in sorted((root / folder).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            yield from ((path, n, text) for n, text in _python_prose(source))
    for reader, patterns in (
        (_markdown_prose, _MARKDOWN_FILES),
        (_toml_prose, _TOML_FILES),
    ):
        for pattern in patterns:
            for path in sorted(root.glob(pattern)):
                text = path.read_text(encoding="utf-8")
                yield from ((path, n, line) for n, line in reader(text))
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        yield from ((path, n, text) for n, text in _notebook_prose(path))


def spelling(root: Path, names: tuple[str, ...] = _PROPER_NAMES) -> None:
    """Reject British spellings in prose.

    The prose is read by `_prose`. The `_BRITISH` pattern is the authoritative
    word list.

    Args:
        root: Repository root.
        names: Proper names that stay as written when they sit in one line.

    Raises:
        ValueError: A prose line holds a British spelling. The message lists
            each file, line, and word.
    """
    found: list[str] = []
    for path, number, text in _prose(root):
        for name in names:
            text = text.replace(name, " ")
        found.extend(
            f"{path.relative_to(root).as_posix()}:{number}: {word[0]}"
            for word in _BRITISH.finditer(text)
        )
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
