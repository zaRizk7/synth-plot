"""Encode project JSON and preserve the original identity and archive bytes.

Use legacy_json for existing identity and archive encodings. Use write_json for
new readable JSON files that must not replace earlier results.
"""

import json
import math
from pathlib import Path

from msgspec import to_builtins
from msgspec.json import encode as encode_json
from msgspec.json import format as format_json
from msgspec.msgpack import encode as encode_msgpack


def legacy_json(
    value: object, *, sort_keys: bool = False, compact: bool = False
) -> bytes:
    """Retain the original JSON bytes for sample keys and archive records.

    Args:
        value: JSON-compatible data to encode in the original byte format.
        sort_keys: Sort dictionary keys in the encoded output when true.
        compact: Omit whitespace after JSON delimiters when true.

    Returns:
        UTF-8 JSON bytes in the requested legacy format.
    """
    return json.dumps(
        value,
        allow_nan=False,
        sort_keys=sort_keys,
        separators=(",", ":") if compact else None,
    ).encode("utf-8")


def require_finite(value: object, message: str) -> None:
    """Reject a non-finite float anywhere in a document.

    Args:
        value: Value or nested document to check.
        message: Text to include in an error or the full commit message under
            review.

    Raises:
        ValueError: A floating point value in the document is non-finite.
    """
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
    """Encode a JSON document with two-space indentation.

    Args:
        value: JSON-compatible data or a struct to encode.
        sort_keys: Sort dictionary keys in the encoded output when true.

    Returns:
        Validated JSON bytes with two-space indentation.
    """
    built = to_builtins(value)
    require_finite(built, "JSON requires finite floats")
    return format_json(
        encode_json(built, order="sorted" if sort_keys else None), indent=2
    )


def write_json(path: Path, value: object, *, sort_keys: bool = False) -> None:
    """Create a JSON file with a final newline. Refuse to replace a file.

    Args:
        path: New output file to create.
        value: JSON-compatible data or a struct to write.
        sort_keys: Sort dictionary keys in the encoded output when true.

    Raises:
        FileExistsError: The destination file already exists.
    """
    payload = pretty_json(value, sort_keys=sort_keys)
    with path.open("xb") as stream:
        stream.write(payload + b"\n")


def deterministic_msgpack(
    value: object, *, error: str = "MessagePack requires finite floats"
) -> bytes:
    """Encode a finite value with map keys in deterministic order.

    Args:
        value: MessagePack-compatible value or typed record.
        error: Message to report for a non-finite value.

    Returns:
        Deterministic MessagePack bytes.
    """
    built = to_builtins(value)
    require_finite(built, error)
    return encode_msgpack(built, order="deterministic")
