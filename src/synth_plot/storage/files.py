"""Writer locks and atomic metadata writes shared by archive formats."""

import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from ..utils.serialization import legacy_json


def atomic_json(path: Path, value: object) -> None:
    """Replace an archive JSON file only after the complete payload is written.

    Args:
        path: Destination path to replace atomically.
        value: JSON-compatible archive metadata.
    """
    payload = legacy_json(value, sort_keys=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload)
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def lock_writer(handle: BinaryIO) -> None:
    """Acquire the archive writer lock without waiting.

    Args:
        handle: Open handle for the archive writer lock.

    Raises:
        ValueError: Another writer already holds the lock.
    """
    if sys.platform == "win32":
        import msvcrt

        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise ValueError("An archive writer is already active") from exc
    else:
        import fcntl

        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("An archive writer is already active") from exc
