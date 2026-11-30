"""Manage temporary files on the destination filesystem."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def temporary_path(directory: Path) -> Iterator[Path]:
    """Create a sibling temporary file and remove it on exit.

    Args:
        directory: Directory in which to create the file.

    Yields:
        The temporary path with its creation handle closed.
    """
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        path = Path(stream.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)
