"""Locate bundled files in source and installed distributions."""

import tomllib
from pathlib import Path
from typing import Any


def resource(relative_path: str) -> Path:
    """Find a shipped resource in a source checkout or an installed wheel.

    Args:
        relative_path: Resource path relative to the project root or wheel data
            root.

    Returns:
        The path inside the checkout or the installed package's resource
        directory.
    """
    package = Path(__file__).resolve().parent.parent
    installed = package / "_resources"
    if installed.is_dir():
        return installed / relative_path
    return package.parents[1] / relative_path


def bundled_toml(name: str) -> dict[str, Any]:
    """Read UTF-8 TOML from the packaged resources.

    Args:
        name: Path relative to the bundled resource root.

    Returns:
        Parsed TOML tables.
    """
    return tomllib.loads(resource(name).read_text(encoding="utf-8"))
