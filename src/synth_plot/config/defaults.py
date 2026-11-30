"""Load the default generation settings shipped with the package.

Use generation_default for values shared by the config loader and direct constructors.
"""

from msgspec import convert

from ..utils.resources import bundled_toml, resource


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


_GENERATION_PATH = "configs/default/generation.toml"
GENERATION_FILE = resource(_GENERATION_PATH)
GENERATION_DEFAULTS = bundled_toml(_GENERATION_PATH)
