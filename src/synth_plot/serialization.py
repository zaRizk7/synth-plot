"""Encode project JSON and preserve the original identity and archive bytes."""

import json
import math
from pathlib import Path

import msgspec


def legacy_json(
    value: object, *, sort_keys: bool = False, compact: bool = False
) -> bytes:
    """Retain the original JSON bytes for sample keys and archive records."""
    return json.dumps(
        value,
        allow_nan=False,
        sort_keys=sort_keys,
        separators=(",", ":") if compact else None,
    ).encode("utf-8")


def require_finite(value: object, message: str) -> None:
    """Reject a non-finite float anywhere in a document."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(message)
    if isinstance(value, dict):
        for key, child in value.items():
            require_finite(key, message)
            require_finite(child, message)
    elif isinstance(value, (list, tuple)):
        for child in value:
            require_finite(child, message)


def pretty_json(value: object, *, sort_keys: bool = False) -> bytes:
    """Encode a JSON document with two-space indentation."""
    built = msgspec.to_builtins(value)
    require_finite(built, "JSON requires finite floats")
    return msgspec.json.format(
        msgspec.json.encode(built, order="sorted" if sort_keys else None), indent=2
    )


def write_json(path: Path, value: object, *, sort_keys: bool = False) -> None:
    """Create a JSON file with a final newline. Refuse to replace a file."""
    payload = pretty_json(value, sort_keys=sort_keys)
    with path.open("xb") as stream:
        stream.write(payload + b"\n")
