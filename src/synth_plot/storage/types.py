"""Types shared by the archive readers."""

from collections.abc import Callable

from ..config.types import FontRegistry

type ArchiveFonts = FontRegistry | Callable[[str], FontRegistry]
