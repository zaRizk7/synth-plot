"""SHA-256 digests for bytes and files."""

import hashlib
from pathlib import Path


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
