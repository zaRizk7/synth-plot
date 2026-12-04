"""Generate module pointers and check review records against Git snapshots."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import io
import json
import os
import posixpath
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import NamedTuple

INDEX = ".agents/verification/related-files.toml"
REFERENCES = ".agents/skills/synth-plot-engineering/references/modules/"
CODE_ROOTS = ("src/synth_plot/", "tests/", "tools/")
TRAILER = "Related-Review: "
BLOCK = re.compile(r"^```related-files\s*\n(.*?)^```\s*$", re.M | re.S)
GROUP_ID = re.compile(r"[a-z][a-z0-9-]*")
LINK = re.compile(r"\[[^\]\n]+\]\(([^)\s]+)\)")


class Entry(NamedTuple):
    """Git file mode and blob ID used to bind a review to its contents."""

    mode: str
    oid: str


class Group(NamedTuple):
    """Expanded related files and optional Python definitions to inspect."""

    files: tuple[str, ...]
    symbols: tuple[str, ...]


class Review(NamedTuple):
    """Review record and the files and definitions to inspect."""

    digest: str
    changes: tuple[str, ...]
    files: tuple[str, ...]
    symbols: tuple[str, ...]


def git(*args: str, data: bytes | None = None) -> bytes:
    """Run Git in the current repository and return its raw output.

    Args:
        *args: Git arguments.
        data: Optional standard input.

    Returns:
        The command output.
    """
    return subprocess.run(
        ["git", *args], input=data, check=True, stdout=subprocess.PIPE
    ).stdout


def entries(revision: str | None) -> dict[str, Entry]:
    """Read the index or a committed tree, including exact paths and modes.

    Args:
        revision: Commit or tree to read. None reads Git's index.

    Returns:
        Tracked entries keyed by repository-relative path.

    Raises:
        ValueError: The index has unresolved merge entries.
    """
    if revision is None:
        raw = git("ls-files", "--stage", "-z")
    else:
        raw = git("ls-tree", "-rz", revision)
    result = {}
    for row in raw.split(b"\0"):
        if not row:
            continue
        metadata, _, path = row.partition(b"\t")
        mode, middle, last = metadata.decode("ascii").split()
        if revision is None and last != "0":
            raise ValueError(
                "Resolve unmerged index entries before related-file review"
            )
        result[os.fsdecode(path)] = Entry(mode, middle if revision is None else last)
    return result


def committed_base(revision: str | None, *, amend: bool = False) -> dict[str, Entry]:
    """Read the comparison tree for a staged or committed change.

    Args:
        revision: Commit to check. None compares the staged tree with HEAD.
        amend: Compare the staged tree with the first parent of HEAD.

    Returns:
        First-parent entries, or an empty mapping before the first commit.
    """
    ref = ("HEAD^1" if amend else "HEAD") if revision is None else f"{revision}^1"
    found = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", ref],
        check=False,
        stdout=subprocess.PIPE,
    )
    return (
        entries(found.stdout.decode("ascii").strip()) if found.returncode == 0 else {}
    )


def read_blobs(tree: dict[str, Entry], paths: set[str]) -> dict[str, bytes]:
    """Read selected regular files from their Git objects in one batch.

    Args:
        tree: File entries in the snapshot.
        paths: Files to read.

    Returns:
        File bytes keyed by path.

    Raises:
        ValueError: A requested entry is missing or is not a regular file.
    """
    selected = sorted(paths)
    for path in selected:
        if path not in tree or tree[path].mode not in {"100644", "100755"}:
            raise ValueError(f"Expected a tracked regular file: {path}")
    if not selected:
        return {}
    ids = "".join(f"{tree[path].oid}\n" for path in selected)
    output = io.BytesIO(git("cat-file", "--batch", data=ids.encode("ascii")))
    result = {}
    for path in selected:
        _, kind, size = output.readline().split()
        if kind != b"blob":
            raise ValueError(f"Expected a Git blob for {path}")
        result[path] = output.read(int(size))
        output.read(1)
    return result


def source_file(path: str) -> bool:
    """Check whether a path needs a module reference.

    Args:
        path: Repository-relative tracked path.

    Returns:
        True for project Python source, tests, or tools.
    """
    return path.startswith(CODE_ROOTS) and path.endswith(".py")


def reference_file(path: str) -> bool:
    """Identify a module reference page.

    Args:
        path: Repository-relative tracked path.

    Returns:
        True for a Markdown page in the module reference directory.
    """
    return path.startswith(REFERENCES) and path.endswith(".md")


def declaration_symbols(code: bytes, path: str) -> set[str]:
    """Read named top-level definitions and class members without importing code.

    Args:
        code: Python file bytes.
        path: Filename used in diagnostics.

    Returns:
        Function, class, and type alias names, including qualified class members.
    """

    def names(body: list[ast.stmt], prefix: str = "") -> set[str]:
        declared = set()
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + node.name
                declared.add(name)
                if isinstance(node, ast.ClassDef):
                    declared.update(names(node.body, name + "."))
            elif isinstance(node, ast.TypeAlias):
                declared.add(prefix + node.name.id)
        return declared

    return names(ast.parse(code, filename=path).body)


def _module_groups(
    page: str, source: bytes, files: set[str]
) -> Iterator[tuple[str, dict]]:
    """Validate links and group declarations on one module reference page.

    Yields:
        The group name and its declarations in file order.
    """
    text = source.decode("utf-8")
    for link in LINK.findall(BLOCK.sub("", text)):
        path = link.partition("#")[0]
        if path and ":" not in path and not path.startswith("//"):
            target = posixpath.normpath(posixpath.join(posixpath.dirname(page), path))
            if target not in files:
                raise ValueError(f"Broken module reference in {page}: {link}")
    for block in BLOCK.findall(text):
        for name, value in tomllib.loads(block).items():
            if (
                GROUP_ID.fullmatch(name) is None
                or not isinstance(value, dict)
                or value.keys() - {"files", "prefixes", "symbols", "fallback"}
                or not isinstance(value.get("fallback", False), bool)
                or any(
                    not isinstance(items, list)
                    or not all(isinstance(item, str) and item for item in items)
                    for key, items in value.items()
                    if key != "fallback"
                )
            ):
                raise ValueError(f"Invalid or duplicate group {name!r} in {page}")
            yield name, value


def _group_members(
    page: str,
    value: dict,
    files: set[str],
    contents: dict[str, bytes],
    definitions: dict[str, set[str]],
) -> set[str]:
    """Expand the file and symbol pointers in a validated declaration.

    Returns:
        Paths included in this review group.
    """
    members = {page, *value.get("files", [])}
    for prefix in value.get("prefixes", []):
        found = {
            path for path in files if path.startswith(prefix) and source_file(path)
        }
        if not prefix.endswith("/") or not found:
            raise ValueError(f"Unknown Python directory prefix {prefix!r} in {page}")
        members.update(found)
    for pointer in value.get("symbols", []):
        path, _, symbol = pointer.partition(":")
        if not source_file(path) or path not in files:
            raise ValueError(f"Unknown Python file in {pointer!r} in {page}")
        if path not in definitions:
            definitions[path] = declaration_symbols(contents[path], path)
        if symbol not in definitions[path]:
            raise ValueError(f"Unknown symbol {pointer!r} in {page}")
        members.add(path)
    if INDEX in members:
        raise ValueError(f"{page} points to the generated index")
    if missing := members - files:
        raise ValueError(f"Unknown pointer in {page}: {', '.join(sorted(missing))}")
    return members


def generate(files: set[str], contents: dict[str, bytes]) -> dict[str, Group]:
    """Expand module references into groups and check coverage and pointers.

    Args:
        files: All paths in the snapshot.
        contents: Python and module-reference bytes.

    Returns:
        Groups with deterministic member and symbol order.

    Raises:
        ValueError: A declaration, pointer, or coverage rule is invalid.
    """
    groups = {}
    definitions: dict[str, set[str]] = {}
    covered: set[str] = set()
    fallback: str | None = None
    for page in sorted(path for path in files if reference_file(path)):
        for name, value in _module_groups(page, contents[page], files):
            if name in groups:
                raise ValueError(f"Invalid or duplicate group {name!r} in {page}")
            if value.get("fallback", False):
                if fallback is not None:
                    raise ValueError(f"Multiple fallback groups: {fallback}, {name}")
                fallback = name
            members = _group_members(page, value, files, contents, definitions)
            covered.update(members)
            groups[name] = Group(
                tuple(sorted(members)), tuple(sorted(set(value.get("symbols", []))))
            )

    if missing_code := {path for path in files if source_file(path)} - covered:
        raise ValueError(f"Unmapped Python file: {', '.join(sorted(missing_code))}")
    if fallback is not None:
        group = groups[fallback]
        remaining = files - covered - {INDEX}
        groups[fallback] = Group(
            tuple(sorted(remaining.union(group.files))), group.symbols
        )
    if not groups:
        raise ValueError("No related-file groups found in module references")
    return groups


def serialize(groups: dict[str, Group]) -> bytes:
    """Write the generated index with stable order and no snapshot data.

    Args:
        groups: Expanded declarations.

    Returns:
        UTF-8 TOML index bytes.
    """
    lines = ["# Generated by tools/related_review.py generate."]
    for name, group in sorted(groups.items()):
        lines.extend(("", f"[{name}]", "files = ["))
        lines.extend(
            f"    {json.dumps(path, ensure_ascii=False)}," for path in group.files
        )
        lines.append("]")
        if group.symbols:
            lines.append("symbols = " + json.dumps(group.symbols, ensure_ascii=False))
    return ("\n".join(lines) + "\n").encode("utf-8")


def parse_index(content: bytes) -> dict[str, Group]:
    """Read group membership from a tracked generated index.

    Args:
        content: UTF-8 index bytes from Git.

    Returns:
        The recorded groups keyed by ID.

    Raises:
        ValueError: An index group has an invalid entry.
    """
    groups = {}
    for name, value in tomllib.loads(content.decode("utf-8")).items():
        if (
            not isinstance(value, dict)
            or "files" not in value
            or value.keys() - {"files", "symbols"}
            or any(
                not isinstance(items, list)
                or not all(isinstance(item, str) for item in items)
                for items in value.values()
            )
        ):
            raise ValueError(f"Invalid generated index entry for {name!r}")
        groups[name] = Group(tuple(value["files"]), tuple(value.get("symbols", ())))
    return groups


def snapshot_groups(tree: dict[str, Entry]) -> dict[str, Group]:
    """Expand and verify the tracked index for this snapshot.

    Args:
        tree: Entries in the staged or committed tree.

    Returns:
        The validated groups.

    Raises:
        ValueError: The index or one of its members is stale or invalid.
    """
    paths = {path for path in tree if source_file(path) or reference_file(path)}
    contents = read_blobs(tree, paths | {INDEX})
    groups = generate(set(tree), contents)
    if contents[INDEX] != serialize(groups):
        try:
            stored = parse_index(contents[INDEX])
        except ValueError:
            stored = {}
        changed = sorted(
            name
            for name in stored.keys() | groups.keys()
            if stored.get(name) != groups.get(name)
        )
        detail = f" Affected groups: {', '.join(changed)}." if changed else ""
        raise ValueError(
            f"Stale generated index {INDEX}.{detail} "
            "Run uv run --locked --no-sync python tools/related_review.py "
            "generate and stage the result."
        )
    for group in groups.values():
        for path in group.files:
            if tree[path].mode not in {"100644", "100755"}:
                raise ValueError(f"Expected a tracked regular file: {path}")
    return groups


def compute_reviews(
    before: dict[str, Entry], after: dict[str, Entry]
) -> dict[str, Review]:
    """Compute valid review digests and locate groups that a change affects.

    Args:
        before: Comparison tree.
        after: Staged or committed tree to review.

    Returns:
        The expected review records keyed by group ID.

    Raises:
        ValueError: Related review is active but its generated index was removed.
    """
    if INDEX not in after:
        if INDEX in before:
            raise ValueError(f"Cannot remove the generated index {INDEX}")
        return {}
    old_groups = (
        parse_index(read_blobs(before, {INDEX})[INDEX]) if INDEX in before else {}
    )
    new_groups = snapshot_groups(after)
    reviews = {}
    for name in sorted(old_groups.keys() | new_groups.keys()):
        old = old_groups.get(name)
        new = new_groups.get(name)
        paths = set(old.files if old else ()) | set(new.files if new else ())
        changes = {path for path in paths if before.get(path) != after.get(path)}
        if old != new:
            changes.add(INDEX)
        group = new or old
        assert group is not None
        rows = [(path, after.get(path)) for path in sorted(paths)]
        payload = json.dumps(
            [name, new is None, group.symbols, rows], ensure_ascii=True
        )
        reviews[name] = Review(
            hashlib.sha256(payload.encode("ascii")).hexdigest(),
            tuple(sorted(changes)),
            tuple(sorted(paths)),
            group.symbols,
        )
    return reviews


def validate_reviews(
    message: str, revision: str | None = None, *, amend: bool = False
) -> None:
    """Require one matching review record per affected group.

    Args:
        message: Proposed or recorded commit message.
        revision: Commit to review. None reads the index.
        amend: Compare the staged tree with the first parent of HEAD.

    Raises:
        ValueError: A review record is missing, duplicated, invalid, or stale.
    """
    reviews = compute_reviews(committed_base(revision, amend=amend), entries(revision))
    seen = set()
    for line in message.strip().splitlines():
        if not line.startswith(TRAILER):
            continue
        fields = line[len(TRAILER) :].strip().split(maxsplit=2)
        if len(fields) != 3 or fields[2] == "<review result>":
            raise ValueError(
                "Related-Review requires a group ID, digest, and review result"
            )
        group, digest, _ = fields
        if group in seen:
            raise ValueError(f"Duplicate Related-Review for {group}")
        if group not in reviews:
            raise ValueError(f"Unknown Related-Review group {group}")
        if digest != reviews[group].digest:
            raise ValueError(
                f"Stale Related-Review for {group}. Review the current snapshot."
            )
        seen.add(group)
    if missing := {name for name, review in reviews.items() if review.changes} - seen:
        raise ValueError(f"Missing Related-Review for {', '.join(sorted(missing))}")


def module_name(path: str) -> str:
    """Translate a package file path to its dotted import name.

    Args:
        path: Python source path within the src directory.

    Returns:
        The absolute import name.
    """
    parts = PurePosixPath(path).with_suffix("").parts[1:]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def direct_imports(code: bytes, path: str, modules: set[str]) -> set[str]:
    """Resolve static imports that name known repository modules.

    Args:
        code: Python source bytes.
        path: Path of the importing module.
        modules: Known repository import names.

    Returns:
        Direct internal imports, including resolvable relative imports.
    """
    package = module_name(path)
    if not path.endswith("/__init__.py"):
        package = package.rpartition(".")[0]
    imported: set[str] = set()
    for node in ast.walk(ast.parse(code, filename=path)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                if not package or node.level > len(package.split(".")):
                    continue
                base = importlib.util.resolve_name("." * node.level + base, package)
            imported.add(base)
            imported.update(f"{base}.{alias.name}" for alias in node.names)
    return imported & modules


def show_staged(*, amend: bool = False) -> None:
    """List staged review groups, pointers, templates, and import changes."""
    before, after = committed_base(None, amend=amend), entries(None)
    changed_sources: set[str] = set()
    for name, review in compute_reviews(before, after).items():
        if not review.changes:
            continue
        print(f"Review {name}: {', '.join(review.changes)}")
        for path in review.files:
            print(f"  {'removed: ' if path not in after else ''}{path}")
        for pointer in review.symbols:
            print(f"  definition: {pointer}")
        print(f"{TRAILER}{name} {review.digest} <review result>")
        changed_sources.update(path for path in review.changes if source_file(path))
    old_code = read_blobs(before, changed_sources & before.keys())
    new_code = read_blobs(after, changed_sources & after.keys())
    old_modules = {
        module_name(path)
        for path in before
        if path.startswith("src/") and source_file(path)
    }
    new_modules = {
        module_name(path)
        for path in after
        if path.startswith("src/") and source_file(path)
    }
    for path in sorted(changed_sources):
        old = direct_imports(old_code.get(path, b""), path, old_modules)
        new = direct_imports(new_code.get(path, b""), path, new_modules)
        for action, names in (("added", new - old), ("removed", old - new)):
            if names:
                print(f"{path}: {action} imports {', '.join(sorted(names))}")


def main() -> int:
    """Run the related-file generator or staged review command.

    Returns:
        Zero on success, one on validation or Git failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generation = commands.add_parser("generate")
    generation.add_argument("--staged", action="store_true")
    staged = commands.add_parser("staged")
    staged.add_argument("--amend", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "staged":
            show_staged(amend=args.amend)
        else:
            if args.staged:
                tree = entries(None)
                files = set(tree)
                contents = read_blobs(
                    tree,
                    {
                        path
                        for path in files
                        if source_file(path) or reference_file(path)
                    },
                )
            else:
                raw = git(
                    "ls-files", "-z", "--cached", "--others", "--exclude-standard"
                )
                files = {
                    os.fsdecode(path)
                    for path in raw.split(b"\0")
                    if path and Path(os.fsdecode(path)).is_file()
                }
                contents = {
                    path: Path(path).read_bytes()
                    for path in files
                    if source_file(path) or reference_file(path)
                }
            output = Path(INDEX)
            index = serialize(generate(files, contents))
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(index)
    except (ValueError, OSError, SyntaxError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
