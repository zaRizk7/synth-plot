"""Run the same verification checks on local and hosted environments.

Use the Poe verify task with core, metrics, torch, or all to select the
verification environment.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Iterator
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
STRICT_PREFIXES = tuple(
    path.removeprefix("src/synth_plot/")
    for path in tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "tool"
    ]["synth_plot"]["gates"]["strict_paths"]
)
CONTAINER_BASES = ("dict", "list", "set", "frozenset", "tuple", "UserDict", "UserList")
CONTAINER_EXCEPTIONS = (
    ("loading/definition.py", "ReadOnlyDict"),
    ("torch/batch.py", "BatchFields"),
)
# Report dispatchers call the metric owners and compute no score.
EVAL_DISPATCHERS = {
    "eval/evaluator.py": ("_measure", "report"),
    "eval/reporting.py": ("build_report", "evaluate_masks", "evaluate_sample"),
    "eval/robustness.py": ("robustness_report",),
}
SCORE_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.FloorDiv)
SCORE_CALLS = (
    "sum",
    "mean",
    "prod",
    "dot",
    "count_nonzero",
    "divide",
    "true_divide",
    "truediv",
    "subtract",
    "multiply",
    "power",
)
# `layering` and `check_torch_layer` already reject Torch.
EVAL_PACKAGES_BANNED = ("torchvision", "transformers", "zipfile")
ZIP_OWNERS = (
    "storage.zip",
    "storage.bundles",
    "storage.Archive",
    "storage.archive.Archive",
    "storage.archive.open_archive",
    "storage.open_archive",
    "storage.write_dataset",
    "storage.write_sample_files",
)
ZIP_NAMES = frozenset(owner.rpartition(".")[2] for owner in ZIP_OWNERS)
DEVICE_METHODS = ("cpu", "cuda", "to", "numpy")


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


def source_trees(
    root: Path, *, strict: bool = False, under: str = ""
) -> Iterator[tuple[str, ast.Module]]:
    """Parse the source files, or those in the strict paths or under a prefix.

    Yields:
        The POSIX path relative to the root and the syntax tree of each file.
    """
    for path in sorted(root.rglob("*.py")):
        where = path.relative_to(root).as_posix()
        if where.startswith(under) and (
            not strict or where.startswith(STRICT_PREFIXES)
        ):
            yield where, ast.parse(path.read_text(encoding="utf-8"))


def project_imports(tree: ast.AST) -> Iterator[ast.ImportFrom]:
    """Find the relative and `synth_plot` from-imports in a syntax tree.

    Yields:
        Each project import node.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (
            node.level or (node.module or "").split(".")[0] == "synth_plot"
        ):
            yield node


def node_ids(statements: Iterable[ast.stmt]) -> set[int]:
    """Identify every node in a block of statements.

    Returns:
        The object ids of the nodes.
    """
    return {id(node) for statement in statements for node in ast.walk(statement)}


def type_checking_ids(tree: ast.AST) -> set[int]:
    """Identify the nodes that only a type checker reads.

    Returns:
        The object ids of the nodes in `TYPE_CHECKING` blocks.
    """
    return {
        found
        for block in ast.walk(tree)
        if isinstance(block, ast.If) and ast.unparse(block.test) == "TYPE_CHECKING"
        for found in node_ids(block.body)
    }


def check_private_modules(root: Path) -> None:
    """Check that no module file has a private name.

    Raises:
        ValueError: A `_*.py` file other than `__init__.py` and `__main__.py`.
    """
    for path in sorted(root.rglob("_*.py")):
        if path.name not in ("__init__.py", "__main__.py"):
            raise ValueError(f"Private module {path.relative_to(root).as_posix()}")


def check_private_imports(root: Path) -> None:
    """Check that the strict paths import no private name of another module.

    Raises:
        ValueError: A project import names a `_x` outside a `types` module.
    """
    for where, tree in source_trees(root, strict=True):
        for node in project_imports(tree):
            if (node.module or "").rpartition(".")[2] == "types":
                continue
            for alias in node.names:
                if alias.name.startswith("_"):
                    raise ValueError(
                        f"Private name {alias.name} imported in {where}:{node.lineno}"
                    )


def check_reexports(root: Path) -> None:
    """Check that each relative import comes from the module that defines the name.

    Raises:
        ValueError: A module only imports a name that another module takes from it.
    """
    for where, tree in source_trees(root):
        for node in project_imports(tree):
            if not node.level or not node.module:
                continue
            base = (root / where).parents[node.level - 1]
            target = base.joinpath(*node.module.split(".")).with_suffix(".py")
            if not target.is_file():
                continue
            body = ast.parse(target.read_text(encoding="utf-8")).body
            imported = {
                alias.asname or alias.name
                for statement in body
                if isinstance(statement, ast.Import | ast.ImportFrom)
                for alias in statement.names
            }
            for alias in node.names:
                if alias.name in imported:
                    raise ValueError(
                        f"Re-export of {alias.name} in {where}:{node.lineno}"
                    )


def check_container_bases(root: Path) -> None:
    """Check that no class derives from a builtin container.

    Raises:
        ValueError: A class base is a container type that has no exception.
    """
    for where, tree in source_trees(root):
        for node in ast.walk(tree):
            if (
                not isinstance(node, ast.ClassDef)
                or (where, node.name) in CONTAINER_EXCEPTIONS
            ):
                continue
            for base in node.bases:
                name = ast.unparse(base).split("[")[0].rpartition(".")[2]
                if name in CONTAINER_BASES:
                    raise ValueError(
                        f"Class {node.name} derives from {name} in {where}:{node.lineno}"
                    )


def check_function_imports(root: Path) -> None:
    """Check that the strict paths import project modules at module level.

    Raises:
        ValueError: A function body contains a project import.
    """
    for where, tree in source_trees(root, strict=True):
        for function in ast.walk(tree):
            if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                for node in project_imports(function):
                    raise ValueError(
                        f"Project import in {function.name} in {where}:{node.lineno}"
                    )


def check_torch_layer(where: str, tree: ast.Module) -> None:
    """Check that only the torch package imports `synth_plot.torch` at runtime.

    Raises:
        ValueError: A relative import resolves into the torch package.
    """
    guarded = type_checking_ids(tree)
    parts = where.split("/")
    for node in project_imports(tree):
        if not node.level or id(node) in guarded:
            continue
        package = parts[: len(parts) - node.level]
        module = node.module.split(".") if node.module else []
        for alias in node.names:
            if (
                [*package, *module, alias.name][0] == "torch"
                and parts[0] != "torch"
                and (where, alias.name) != ("loading/definition.py", "build_loader")
            ):
                raise ValueError(
                    f"Layer boundary for {ast.unparse(node)} in {where}:{node.lineno}"
                )


def check_metric_dispatcher(root: Path) -> None:
    """Check that `eval/metrics.py` only imports, aliases, and exports.

    Raises:
        ValueError: A statement does more than compose the metric owners.
    """
    for where, tree in source_trees(root, under="eval/metrics.py"):
        for statement in tree.body:
            match statement:
                case (
                    ast.Import()
                    | ast.ImportFrom()
                    | ast.Expr(value=ast.Constant(value=str()))
                    | ast.Assign(targets=[ast.Name()], value=ast.Name())
                    | ast.Assign(targets=[ast.Name(id="__all__")], value=ast.List())
                ):
                    continue
                case _:
                    raise ValueError(
                        f"Metric dispatcher computes in {where}:{statement.lineno}"
                    )


def check_report_dispatchers(root: Path) -> None:
    """Check that the report dispatchers do no score arithmetic.

    Raises:
        ValueError: A dispatcher uses an arithmetic operator or a reduction.
    """
    for where, tree in source_trees(root, under="eval/"):
        for function in ast.walk(tree):
            if not (
                isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
                and function.name in EVAL_DISPATCHERS.get(where, ())
            ):
                continue
            for node in ast.walk(function):
                if (
                    isinstance(node, ast.BinOp) and isinstance(node.op, SCORE_OPERATORS)
                ) or (
                    isinstance(node, ast.Call)
                    and ast.unparse(node.func).rpartition(".")[2] in SCORE_CALLS
                ):
                    raise ValueError(
                        f"Score arithmetic in {function.name} in {where}:{node.lineno}"
                    )


def check_eval_imports(root: Path) -> None:
    """Check the optional, model, and ZIP imports of the evaluation package.

    Raises:
        ValueError: SciPy or scikit-image loads at module scope, or an import
            names a model package or a ZIP owner.
    """
    for where, tree in source_trees(root, under="eval/"):
        deferred = type_checking_ids(tree)
        for function in ast.walk(tree):
            if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                deferred |= node_ids(function.body)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Import | ast.ImportFrom):
                continue
            module = node.module if isinstance(node, ast.ImportFrom) else None
            for alias in node.names:
                name = f"{module}.{alias.name}" if module else alias.name
                package = name.split(".")[0]
                if package in _EXTRA_IMPORTS["metrics"] and id(node) not in deferred:
                    raise ValueError(
                        f"Module-scope import of {name} in {where}:{node.lineno}"
                    )
                if package in EVAL_PACKAGES_BANNED or name.startswith(ZIP_OWNERS):
                    raise ValueError(
                        f"Prohibited import of {name} in {where}:{node.lineno}"
                    )


def check_eval_operations(root: Path) -> None:
    """Check that evaluation opens no ZIP data and moves no array to a device.

    Raises:
        ValueError: An attribute names a ZIP owner, or a call transfers data.
    """
    for where, tree in source_trees(root, under="eval/"):
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ZIP_NAMES:
                raise ValueError(f"ZIP owner {node.attr} in {where}:{node.lineno}")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in DEVICE_METHODS
            ):
                raise ValueError(f"Device transfer in {where}:{node.lineno}")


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
        relative = path.relative_to(root)
        owner = relative.parts[0].removesuffix(".py")
        where = relative.as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        check_torch_layer(where, tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.TypeAlias) and path.name != "types.py":
                raise ValueError(
                    f"Type alias {node.name.id} in {where}:{node.lineno} belongs "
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
                        f"Layer boundary for {name} in {where}:{node.lineno}"
                    )
    return imports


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
            source = ROOT / "src/synth_plot"
            imports = layering(source)
            for check in (
                check_private_modules,
                check_private_imports,
                check_reexports,
                check_container_bases,
                check_function_imports,
                check_metric_dispatcher,
                check_report_dispatchers,
                check_eval_imports,
                check_eval_operations,
            ):
                check(source)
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
