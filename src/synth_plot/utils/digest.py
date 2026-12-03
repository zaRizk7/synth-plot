"""Content and identity digests shared across the package."""

import hashlib
from pathlib import Path

from .serialization import encode_standard_json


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


def identity_digest(value: object) -> str:
    """Return the stable digest of a JSON-compatible key.

    Args:
        value: JSON-compatible data to fingerprint.

    Returns:
        The stable digest of a JSON-compatible key.
    """
    payload = encode_standard_json(value, sort_keys=True, compact=True)
    return hashlib.blake2b(payload, digest_size=20, person=b"synth-plot-v1").hexdigest()
