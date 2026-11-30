"""Identify and verify user-supplied fonts.

Use identify_font to store a portable name and digest. Supply the local registry
again when the spec requires that font.
"""

from collections.abc import Mapping
from pathlib import Path

from msgspec import Struct

from .._digest import byte_sha256

DEFAULT_FONTS = {
    "DejaVu Sans": "DejaVuSans.ttf",
    "DejaVu Serif": "DejaVuSerif.ttf",
    "DejaVu Sans Mono": "DejaVuSansMono.ttf",
}
type FontRegistry = Mapping[str, str | Path]


class FontAsset(Struct, frozen=True, forbid_unknown_fields=True):
    """Identify a custom font by name and content."""

    # Keep the class docstring as published in the sample schema.
    # Attributes:
    #     name: Name under which the custom font is registered.
    #     sha256: Expected hexadecimal SHA-256 digest.

    name: str
    sha256: str


def font_bytes(name: str, registry: FontRegistry) -> bytes:
    """Read a registered TrueType or OpenType file.

    Args:
        name: Registered font name to read.
        registry: Mapping of registered font names to local font paths.

    Returns:
        The bytes of the registered font, independent of its local path.

    Raises:
        ValueError: The registered font file cannot be used.
    """
    if name not in registry:
        raise ValueError(f"Register a local file for custom font {name!r}")
    path = Path(registry[name])
    if path.suffix.lower() not in (".ttf", ".otf"):
        raise ValueError(f"Custom font {name!r} must use a TTF or OTF file")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read custom font {name!r} at {path}") from exc


def identify_font(name: str, registry: FontRegistry) -> FontAsset:
    """Create a portable reference for the registered file.

    Args:
        name: Name under which the font is registered.
        registry: Mapping of registered font names to local font paths.

    Returns:
        A name and SHA-256 digest that identify the font for replay.

    Raises:
        ValueError: The named font file cannot be used.
    """
    return FontAsset(name, byte_sha256(font_bytes(name, registry)))
