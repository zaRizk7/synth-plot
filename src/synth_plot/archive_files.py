"""Shared file operations for archives and release candidates.

Use these operations for file digests, atomic metadata writes, and the writer
lock shared by archive backends.
"""

import hashlib
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from .serialization import legacy_json


def file_sha256(path: Path) -> str:
    """Read a file in blocks and return its SHA-256 digest.

    Args:
        path: Path to the file to hash.

    Returns:
        Hexadecimal SHA-256 digest of the file bytes.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def byte_sha256(payload: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of a byte sequence.

    Args:
        payload: Bytes to hash or write.

    Returns:
        The hexadecimal SHA-256 digest of a byte sequence.
    """
    return hashlib.sha256(payload).hexdigest()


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
