"""Fingerprint the ground truth shared by samples and archives."""

import hashlib

from ..utils.serialization import deterministic_msgpack
from .records import INSTANCE_ARRAYS, Sample

ANNOTATION_DIGEST_VERSION = 2
_LEGACY_ARRAYS = ("observations_data", "path_image", "edges", "visible")


def annotation_digest(
    sample: Sample, *, version: int = ANNOTATION_DIGEST_VERSION
) -> str:
    """Hash the decoded target fields and their metadata.

    Args:
        sample: Sample whose ground truth will be fingerprinted.
        version: Digest contract. Version 1 covers a subset of public instance
            arrays. Version 2 includes all instance arrays and retained targets.

    Returns:
        Hexadecimal SHA-256 digest of the ordered annotations.

    Raises:
        ValueError: The digest version is unsupported.
    """
    if version not in (1, ANNOTATION_DIGEST_VERSION):
        raise ValueError("Unsupported annotation digest version")
    complete = version == ANNOTATION_DIGEST_VERSION
    array_digest = hashlib.sha256(
        deterministic_msgpack([sample.metadata, sample.coordinates.settings()])
    )
    if complete:
        array_digest.update(
            deterministic_msgpack(
                [
                    version,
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
    if complete and (coverage := sample.target_coverage) is not None:
        array_digest.update(deterministic_msgpack((coverage.shape, coverage.dtype.str)))
        array_digest.update(coverage.tobytes())
    for item in sample.paths_for_targets if complete else sample.instances:
        header = (
            [item.id, item.attributes, item.observation_count]
            if complete
            else [item.id, item.attributes]
        )
        array_digest.update(deterministic_msgpack(header))
        for name in INSTANCE_ARRAYS if complete else _LEGACY_ARRAYS:
            array = getattr(item, name)
            if complete:
                array_digest.update(
                    deterministic_msgpack((name, array.shape, array.dtype.str))
                )
            array_digest.update(array.tobytes())
    return array_digest.hexdigest()
