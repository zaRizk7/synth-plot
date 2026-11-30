"""Load the default generation settings shipped with the package.

Use resource to locate files in both a checkout and an installed wheel. Use
generation_default for values shared by the config loader and direct
constructors.
"""

import tomllib
from pathlib import Path

from msgspec import convert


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


def generation_default[T](section: str, key: str, value_type: type[T]) -> T:
    """Read one default using the same type as its configuration field.

    Args:
        section: Section of the packaged generation configuration.
        key: Setting name within the section.
        value_type: Type to which the packaged value is converted.

    Returns:
        The packaged value converted to the requested type.
    """
    return convert(GENERATION_DEFAULTS[section][key], type=value_type)


GENERATION_FILE = resource("configs/default/generation.toml")
GENERATION_DEFAULTS = tomllib.loads(GENERATION_FILE.read_text(encoding="utf-8"))
