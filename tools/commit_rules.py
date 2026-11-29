"""Check staged changes and commit history with one set of repository rules."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any


def git(*args: str, check: bool = True) -> str:
    result = subprocess.run(["git", *args], text=True, capture_output=True, check=check)
    return result.stdout


def _dependency_fields(text: str) -> object:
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


def _require_trailers(
    paths: list[str], before: str, after: str, changes: str
) -> set[str]:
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
    if re.search(r"^\+SEMANTICS_VERSION\s*=\s*(?:\x220\.)?[2-9][0-9]*\b", changes, re.M):
        trailers.add("Semantics-Change")
    return trailers


def validate(
    message: str, paths: list[str], required: set[str], rules: dict[str, Any]
) -> None:
    lines = [line for line in message.strip().splitlines() if not line.startswith("#")]
    subject = lines[0] if lines else ""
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
    if len(lines) < 3 or lines[1]:
        raise ValueError("Use a blank line before commit trailers")
    rest = lines[2:]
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
    trailers: set[str] = set()
    credited: set[tuple[str, str]] = set()
    orchestrator = False
    for line in rest:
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
    if match[3]:
        required = required | {"BREAKING CHANGE"}
    if missing := required - trailers:
        raise ValueError(f"Missing trailer: {', '.join(sorted(missing))}")


def _diff_context(revision: str | None) -> tuple[list[str], str, str, str]:
    if revision is None:
        return (
            git("diff", "--cached", "--name-only", "-z").split("\0")[:-1],
            git("show", "HEAD:pyproject.toml", check=False),
            git("show", ":pyproject.toml", check=False),
            git(
                "diff",
                "--cached",
                "--unified=0",
                "--",
                "pyproject.toml",
                ".github",
                "src/synth_plot/spec.py",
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
            "src/synth_plot/spec.py",
            "src/synth_plot/configs/default/benchmarks.toml",
            "configs/development/benchmarks.toml",
            "tools/verify.py",
        ),
    )


def check_history(rules: dict[str, Any]) -> None:
    for revision in git("rev-list", "--branches", "--tags", "HEAD").splitlines():
        paths, before, after, changes = _diff_context(revision)
        try:
            validate(
                git("show", "-s", "--format=%B", revision),
                paths,
                _require_trailers(paths, before, after, changes),
                rules,
            )
        except ValueError as exc:
            raise ValueError(f"{revision[:8]}: {exc}") from exc


def staged() -> None:
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("pyproject.toml"))
    sub = parser.add_subparsers(dest="command", required=True)
    message = sub.add_parser("message")
    message.add_argument("path", type=Path)
    history = sub.add_parser("history")
    history.add_argument("--advance", action="store_true")
    sub.add_parser("staged")
    args = parser.parse_args()
    rules = tomllib.loads(args.config.read_text(encoding="utf-8"))["tool"][
        "synth_plot"
    ]["commits"]
    try:
        if args.command == "staged":
            staged()
        elif args.command == "message":
            paths, before, after, changes = _diff_context(None)
            validate(
                args.path.read_text(encoding="utf-8"),
                paths,
                _require_trailers(paths, before, after, changes),
                rules,
            )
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
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
