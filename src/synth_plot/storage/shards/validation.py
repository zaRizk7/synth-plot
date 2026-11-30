"""Validate an indexed entry against its stored sample specification."""

from typing import BinaryIO

from msgspec.msgpack import decode as decode_msgpack

from ...spec.records import SampleSpec
from .index import Entry, ShardManifest, read_member
from .records import Record


def read_entry(
    archive: BinaryIO, entry: Entry, manifest: ShardManifest, index: int
) -> tuple[Record, SampleSpec]:
    """Read a record and verify its identity and storage mode.

    Args:
        archive: Open tar file holding the record.
        entry: Index entry naming the record.
        manifest: Archive metadata for the expected split and format.
        index: Expected zero-based sample index.

    Returns:
        The validated record and decoded sample specification.

    Raises:
        ValueError: The entry or stored record disagrees with the archive.
    """
    spec_only = manifest.format == "spec"
    if entry.index != index or (entry.image is None) != spec_only:
        raise ValueError(f"Invalid shard entry for sample {index}")
    record = decode_msgpack(read_member(archive, entry.record), type=Record)
    spec = decode_msgpack(record.spec, type=SampleSpec)
    if (spec.sample_id, spec.split, spec.subset, spec.index) != (
        entry.sample_id,
        manifest.split,
        manifest.subset,
        index,
    ):
        raise ValueError(f"Shard sample identity mismatch at {index}")
    if not spec_only and (
        record.metadata is None
        or record.coordinates is None
        or record.metadata.get("sample_id") != entry.sample_id
    ):
        raise ValueError(f"Missing or mismatched ground truth at {index}")
    return record, spec
