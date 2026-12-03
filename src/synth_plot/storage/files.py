"""Writer locks and atomic metadata writes shared by archive formats."""

import os
import sys
from pathlib import Path
from typing import BinaryIO

from ..utils.files import temporary_path
from ..utils.serialization import encode_standard_json


def atomic_write(path: Path, payload: bytes) -> None:
    """Publish complete archive metadata by replacing the destination file.

    Args:
        path: Destination path to replace atomically.
        payload: Complete file contents.
    """
    with temporary_path(path.parent) as temporary:
        temporary.write_bytes(payload)
        os.replace(temporary, path)


def atomic_json(path: Path, value: object) -> None:
    """Replace an archive JSON file only after the complete payload is written.

    Args:
        path: Destination path to replace atomically.
        value: JSON-compatible archive metadata.
    """
    atomic_write(path, encode_standard_json(value, sort_keys=True))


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
