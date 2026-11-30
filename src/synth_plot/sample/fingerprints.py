"""Fingerprint the ground truth shared by samples and archives."""

import hashlib

from ..utils.serialization import deterministic_msgpack
from .records import Sample


def annotation_digest(sample: Sample) -> str:
    """Hash the decoded target fields and their metadata.

    Args:
        sample: Sample whose ground truth will be fingerprinted.

    Returns:
        Hexadecimal SHA-256 digest of the ordered annotations.
    """
    array_digest = hashlib.sha256(
        deterministic_msgpack([sample.metadata, sample.coordinates.settings()])
    )
    for name, array in sorted(sample.maps.items()):
        array_digest.update(deterministic_msgpack((name, array.shape, array.dtype.str)))
        array_digest.update(array.tobytes())
    for item in sample.instances:
        array_digest.update(deterministic_msgpack([item.id, item.attributes]))
        for array in (
            item.observations_data,
            item.path_image,
            item.edges,
            item.visible,
        ):
            array_digest.update(array.tobytes())
    return array_digest.hexdigest()
