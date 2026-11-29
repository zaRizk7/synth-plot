"""Build a tagged release with a reproducible source timestamp."""

import argparse
import os
import subprocess
import tomllib
from pathlib import Path


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, text=True, capture_output=True
    ).stdout.strip()


def build(output: Path) -> None:
    """Build the current clean release tag into the selected directory."""
    if git("branch", "--show-current") != "main" or git("status", "--porcelain"):
        raise ValueError("Use a clean main checkout to build the release")
    package = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    tag = f"v{package}"
    if git("rev-parse", f"{tag}^{{commit}}") != git("rev-parse", "HEAD"):
        raise ValueError("HEAD must match the package release tag")
    timestamp = git("show", "-s", "--format=%ct", f"{tag}^{{commit}}")
    subprocess.run(
        ["uv", "build", "--no-sources", "--out-dir", str(output)],
        check=True,
        env={**os.environ, "SOURCE_DATE_EPOCH": timestamp},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    build(parser.parse_args().out)
