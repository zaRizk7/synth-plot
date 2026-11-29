"""Load the default generation settings shipped with the package."""

import tomllib
from pathlib import Path

import msgspec


def resource(relative_path: str) -> Path:
    """Find a shipped resource in a source checkout or an installed wheel."""
    package = Path(__file__).resolve().parent
    installed = package / "_resources"
    if installed.is_dir():
        return installed / relative_path
    return package.parents[1] / relative_path


GENERATION_FILE = resource("configs/default/generation.toml")
GENERATION_DEFAULTS = tomllib.loads(GENERATION_FILE.read_text(encoding="utf-8"))


def generation_default[T](section: str, key: str, value_type: type[T]) -> T:
    """Read one default using the same type as its configuration field."""
    return msgspec.convert(GENERATION_DEFAULTS[section][key], type=value_type)
