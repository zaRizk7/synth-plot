"""Fingerprint the ground truth shared by samples and archives."""

import hashlib

from ..utils.serialization import deterministic_msgpack
from .coordinates import swap_archive_plot_bounds
from .records import INSTANCE_ARRAYS, Sample

ANNOTATION_DIGEST_VERSION = 2


def annotation_digest(sample: Sample) -> str:
    """Hash the decoded target fields and their metadata.

    Args:
        sample: Sample whose ground truth will be fingerprinted.

    Returns:
        Hexadecimal SHA-256 digest of the ordered annotations.
    """
    coordinates = swap_archive_plot_bounds(sample.coordinates)
    array_digest = hashlib.sha256(
        deterministic_msgpack([sample.metadata, coordinates.settings()])
    )
    array_digest.update(
        deterministic_msgpack(
            [
                ANNOTATION_DIGEST_VERSION,
                sample.target_paths is not None,
                sample.target_profile,
                len(sample.maps),
                len(sample.paths_for_targets),
                sample.target_coverage is not None,
            ]
        )
    )
    for name, array in sorted(sample.maps.items()):
        array_digest.update(deterministic_msgpack((name, array.shape, array.dtype.str)))
        array_digest.update(array.tobytes())
    if (coverage := sample.target_coverage) is not None:
        array_digest.update(deterministic_msgpack((coverage.shape, coverage.dtype.str)))
        array_digest.update(coverage.tobytes())
    for item in sample.paths_for_targets:
        array_digest.update(
            deterministic_msgpack([item.id, item.attributes, item.observation_count])
        )
        for name in INSTANCE_ARRAYS:
            array = getattr(item, name)
            array_digest.update(
                deterministic_msgpack((name, array.shape, array.dtype.str))
            )
            array_digest.update(array.tobytes())
    return array_digest.hexdigest()
