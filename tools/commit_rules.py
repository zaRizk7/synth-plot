"""Check staged changes and commit history with one set of repository rules.

The local Git hooks invoke this tool for staged work and commit messages. The
history command checks all branch and tag commits.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from related_review import INDEX, show_staged, validate_reviews

_SPEC_PATH = "src/synth_plot/spec/records.py"
_PROTOTYPE_SPEC_PATH = "src/synth_plot/spec.py"


def git(*args: str, check: bool = True) -> str:
    """Return the standard output of a repository Git command.

    Args:
        check: Raise on a nonzero Git exit status when true.
        *args: Positional arguments passed to the underlying command or
            constructor.

    Returns:
        The standard output of a repository Git command.
    """
    result = subprocess.run(["git", *args], text=True, capture_output=True, check=check)
    return result.stdout


def _dependency_fields(text: str) -> object:
    """Extract the project settings that affect dependency resolution.

    Args:
        text: Input text to parse.

    Returns:
        Project values that affect dependency resolution.
    """
    if not text:
        return None
    data = tomllib.loads(text)
    project = data.get("project", {})
    return (
        project.get("dependencies"),
        project.get("optional-dependencies"),
        data.get("dependency-groups"),
        data.get("build-system"),
        data.get("tool", {}).get("uv"),
    )


def _scopes(paths: list[str], rules: dict[str, Any]) -> set[str]:
    """Find the commit scopes that own the changed paths.

    Args:
        paths: Paths in series index order.
        rules: Commit validation rules loaded from the project configuration.

    Returns:
        Scope names accepted for the set of changed paths.
    """
    owners: set[str] = set()
    for path in paths:
        owner = next(
            (
                name
                for match, name in rules["scope_paths"].items()
                if path == match or (match.endswith("/") and path.startswith(match))
            ),
            None,
        )
        if owner:
            owners.add(owner)
        elif path.startswith("src/synth_plot/"):
            part = path.removeprefix("src/synth_plot/").split("/", 1)[0]
            owners.update((Path(part).stem, "synth_plot"))
        elif not path.startswith("tests/") and path not in (
            "pyproject.toml",
            "uv.lock",
        ):
            owners.add("project")
    return owners or {"project"}


def _semantics_version(revision: str) -> int | tuple[int, int] | None:
    """Read the render semantics version from a commit or the index.

    Args:
        revision: Git revision, or an empty string for the index.

    Returns:
        The major and minor numbers, or the integer in a prototype commit.

    Raises:
        ValueError: The version declaration does not use MAJOR.MINOR.
    """
    prototype = bool(revision) and not git("show", f"{revision}:{INDEX}", check=False)
    source = git("show", f"{revision}:{_SPEC_PATH}", check=False)
    if prototype and not source:
        source = git("show", f"{revision}:{_PROTOTYPE_SPEC_PATH}", check=False)
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
        else:
            continue
        if any(
            isinstance(target, ast.Name) and target.id == "SEMANTICS_VERSION"
            for target in targets
        ):
            value = statement.value
            if (
                prototype
                and isinstance(value, ast.Constant)
                and type(value.value) is int
            ):
                return value.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                match = re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", value.value)
                if match:
                    return int(match[1]), int(match[2])
            raise ValueError("Render semantics version must use MAJOR.MINOR")
    return None


def _require_trailers(
    paths: list[str],
    before: str,
    after: str,
    changes: str,
    revision: str | None = None,
    *,
    amend: bool = False,
) -> set[str]:
    """Find additional trailers required by the changes.

    Args:
        paths: Paths in series index order.
        before: Contents of the preceding project configuration.
        after: Contents of the new project configuration.
        changes: Unified diff to inspect for relevant edits.
        revision: Commit under audit. None checks the index.
        amend: Validate the staged tree against the first parent of HEAD.

    Returns:
        Names of required change trailers other than contributor credit.
    """
    trailers: set[str] = set()
    if "uv.lock" in paths or (
        "pyproject.toml" in paths
        and _dependency_fields(before) != _dependency_fields(after)
    ):
        trailers.add("Dependency-Change")
    if before and re.search(
        r"^[+-].*(--cov-fail-under|--max-median-seconds|--max-traced-bytes|statement_coverage_percent|median_seconds|traced_bytes|THRESHOLD|synth_plot\.commits)",
        changes,
        re.M,
    ):
        trailers.add("Threshold-Change")
    if _SPEC_PATH in paths or _PROTOTYPE_SPEC_PATH in paths:
        previous = _semantics_version(
            f"{revision}^1" if revision else ("HEAD^1" if amend else "HEAD")
        )
        current = _semantics_version(revision or "")
        if isinstance(current, int) and current > (
            previous if isinstance(previous, int) else 1
        ):
            trailers.add("Semantics-Change")
        elif (
            isinstance(current, tuple)
            and isinstance(previous, tuple)
            and current > previous
        ):
            trailers.add("Semantics-Change")
        elif isinstance(current, tuple) and isinstance(previous, int):
            trailers.add("Semantics-Change")
    return trailers


def validate(
    message: str,
    paths: list[str],
    required: set[str],
    rules: dict[str, Any],
    *,
    own_every_path: bool = False,
) -> None:
    """Check the commit subject, body, and trailers against the project rules.

    Args:
        message: Text to include in an error or the full commit message under
            review.
        paths: Paths in series index order.
        required: Extra trailers required by the observed change.
        rules: Commit validation rules loaded from the project configuration.
        own_every_path: Require the scope to own every changed path under
            `src/synth_plot/`. Scope `synth_plot` owns all of them.

    Raises:
        ValueError: The subject, body, scope, or trailers fail validation.
    """
    lines = [line for line in message.strip().splitlines() if not line.startswith("#")]
    breaking = _validate_subject(
        lines[0] if lines else "", paths, rules, own_every_path=own_every_path
    )
    if len(lines) < 3 or lines[1]:
        raise ValueError("Use a blank line before commit trailers")
    trailers = _validate_trailers(_trailer_lines(lines[2:], rules), rules)
    if breaking:
        required = required | {"BREAKING CHANGE"}
    if missing := required - trailers:
        raise ValueError(f"Missing trailer: {', '.join(sorted(missing))}")


def _validate_subject(
    subject: str, paths: list[str], rules: dict[str, Any], *, own_every_path: bool
) -> bool:
    """Check the subject format and ownership scope.

    Returns:
        Whether the subject declares a breaking change.
    """
    match = re.fullmatch(r"([a-z]+)\(([a-z][a-z0-9_-]*)\)(!)?: ([a-z0-9].*)", subject)
    if (
        not match
        or match[1] not in rules["types"]
        or len(subject) > rules["max_subject"]
        or subject.endswith(".")
    ):
        raise ValueError("Invalid commit subject")
    if match[2] not in _scopes(paths, rules):
        raise ValueError(f"Commit scope {match[2]!r} does not match the changed paths")
    if own_every_path and match[2] != "synth_plot":
        for path in paths:
            if path.startswith("src/synth_plot/") and match[2] not in _scopes(
                [path], rules
            ):
                raise ValueError(f"Commit scope {match[2]!r} does not own {path}")
    return bool(match[3])


def _trailer_lines(rest: list[str], rules: dict[str, Any]) -> list[str]:
    """Validate the optional commit body.

    Returns:
        Commit trailer lines after the body.
    """
    if rest[0].startswith("- "):
        if "" not in rest:
            raise ValueError("Use a blank line between commit body and trailers")
        separator = rest.index("")
        body, rest = rest[:separator], rest[separator + 1 :]
        forbidden = (
            r"\b(?:" + "|".join(map(re.escape, rules["forbidden_body_words"])) + r")\b"
        )
        if len(body) > rules["max_body_lines"] or any(
            not line.startswith("- ")
            or len(line) > rules["max_body_line"]
            or line.endswith(".")
            or ";" in line
            or re.search(forbidden, line, re.I)
            for line in body
        ):
            raise ValueError("Invalid commit body")
    return rest


def _validate_trailers(rest: list[str], rules: dict[str, Any]) -> set[str]:
    """Check trailer syntax, duplicates, and contributor credit.

    Returns:
        The names of the trailers present in the message.
    """
    trailers: set[str] = set()
    credited: set[tuple[str, str]] = set()
    orchestrator = False
    for line in rest:
        if line.startswith("Related-Review: "):
            continue
        name, colon, value = line.partition(": ")
        if (
            not colon
            or not value
            or name
            not in (
                "Co-authored-by",
                "Dependency-Change",
                "Threshold-Change",
                "Semantics-Change",
                "BREAKING CHANGE",
            )
        ):
            raise ValueError(f"Invalid commit trailer {line!r}")
        if name == "Co-authored-by":
            author = re.fullmatch(r"(.+) \(([^)]+)\) <([^<>\s]+@[^<>\s]+)>", value)
            if not author:
                raise ValueError("Use a model, roles and email in Co-authored-by")
            roles = author[2].split(", ")
            if roles != [role for role in rules["roles"] if role in roles]:
                raise ValueError("Invalid or out-of-order contributor roles")
            identity = (author[1], author[3])
            if identity in credited:
                raise ValueError("Duplicate co-author")
            credited.add(identity)
            orchestrator |= "Orchestrator" in roles
        elif name in trailers:
            raise ValueError(f"Duplicate {name} trailer")
        trailers.add(name)
    if not orchestrator:
        raise ValueError("Credit an Orchestrator in Co-authored-by")
    return trailers


def _diff_context(
    revision: str | None, *, amend: bool = False
) -> tuple[list[str], str, str, str]:
    """Read the changed paths, settings, and diff needed to validate a commit.

    Args:
        revision: Commit to examine. Omit to use the staged changes.
        amend: Compare staged files with the first parent of HEAD.

    Returns:
        Changed file paths, old and new TOML, and the relevant diff text.
    """
    if revision is None:
        base = "HEAD^1" if amend else "HEAD"
        resolved = git("rev-parse", "--verify", "--quiet", base, check=False).strip()
        if not resolved:
            resolved = (
                subprocess.check_output(
                    ["git", "hash-object", "-t", "tree", "--stdin"], input=b""
                )
                .decode("ascii")
                .strip()
            )
        return (
            git("diff", "--cached", "--name-only", "-z", resolved).split("\0")[:-1],
            git("show", f"{base}:pyproject.toml", check=False),
            git("show", ":pyproject.toml", check=False),
            git(
                "diff",
                "--cached",
                "--unified=0",
                resolved,
                "--",
                "pyproject.toml",
                ".github",
                "src/synth_plot/configs/default/benchmarks.toml",
                "configs/development/benchmarks.toml",
                "tools/verify.py",
            ),
        )
    return (
        git(
            "diff-tree", "--root", "--no-commit-id", "--name-only", "-r", "-z", revision
        ).split("\0")[:-1],
        git("show", f"{revision}^:pyproject.toml", check=False),
        git("show", f"{revision}:pyproject.toml", check=False),
        git(
            "show",
            "--format=",
            "--unified=0",
            revision,
            "--",
            "pyproject.toml",
            ".github",
            "src/synth_plot/configs/default/benchmarks.toml",
            "configs/development/benchmarks.toml",
            "tools/verify.py",
        ),
    )


def check_history(rules: dict[str, Any]) -> None:
    """Validate every commit reachable from local branches and tags.

    Args:
        rules: Commit validation rules loaded from the project configuration.

    Raises:
        ValueError: A reachable commit fails the message or trailer rules.
    """
    head = ("HEAD",) if git("rev-parse", "--verify", "HEAD", check=False) else ()
    for revision in git("rev-list", "--branches", "--tags", *head).splitlines():
        paths, before, after, changes = _diff_context(revision)
        try:
            message = git("show", "-s", "--format=%B", revision)
            validate(
                message,
                paths,
                _require_trailers(paths, before, after, changes, revision),
                rules,
            )
            validate_reviews(message, revision)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"{revision[:8]}: {exc}") from exc


def staged(*, amend: bool = False) -> None:
    """Check staged Python files and whitespace before committing."""
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    show_staged(amend=amend)
    sys.stdout.flush()
    paths = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split(
        "\0"
    )[:-1]
    for path in paths:
        if path.endswith(".py"):
            content = git("show", f":{path}")
            for operation in (("check",), ("format", "--check")):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "ruff",
                        *operation,
                        "--stdin-filename",
                        path,
                        "-",
                    ],
                    input=content,
                    text=True,
                    check=True,
                )


def main() -> int:
    """Run the requested commit check and return its exit status.

    Returns:
        Zero when checks pass and one when validation fails.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("pyproject.toml"))
    sub = parser.add_subparsers(dest="command", required=True)
    message = sub.add_parser("message")
    message.add_argument("path", type=Path)
    message.add_argument("--amend", action="store_true")
    history = sub.add_parser("history")
    history.add_argument("--advance", action="store_true")
    staged_command = sub.add_parser("staged")
    staged_command.add_argument("--amend", action="store_true")
    args = parser.parse_args()
    rules = tomllib.loads(args.config.read_text(encoding="utf-8"))["tool"][
        "synth_plot"
    ]["commits"]
    try:
        if args.command == "staged":
            staged(amend=args.amend or os.getenv("SYNTH_PLOT_AMEND") == "1")
        elif args.command == "message":
            amend = args.amend or os.getenv("SYNTH_PLOT_AMEND") == "1"
            paths, before, after, changes = _diff_context(None, amend=amend)
            text = args.path.read_text(encoding="utf-8")
            validate(
                text,
                paths,
                _require_trailers(paths, before, after, changes, amend=amend),
                rules,
                own_every_path=True,
            )
            validate_reviews(text, amend=amend)
        else:
            check_history(rules)
            if args.advance:
                subprocess.run(
                    ["uv", "run", "--locked", "--extra", "all", "poe", "verify", "all"],
                    check=True,
                )
                marker = Path(
                    git("rev-parse", "--git-path", "synth-plot-audit").strip()
                )
                marker.write_text(
                    git("rev-parse", "HEAD").strip() + "\n", encoding="utf-8"
                )
    except (ValueError, OSError, SyntaxError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
