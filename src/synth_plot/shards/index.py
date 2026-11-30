"""Describe shard indexes and verify their member payloads.

Use read_member for random access. It checks both the indexed byte range and the
member digest.
"""

import tarfile
from pathlib import Path
from typing import BinaryIO, Literal

import msgspec

from ..archive_files import byte_sha256

SHARD_SCHEMA: Literal[2] = 2


class Member(msgspec.Struct, frozen=True):
    """A tar member's byte range and expected digest.

    Attributes:
        offset: Source offset in the units of the enclosing record.
        size: Dimensions or indexed length in the units of the enclosing record.
        sha256: Expected hexadecimal SHA-256 digest.
    """

    offset: int
    size: int
    sha256: str


class Entry(msgspec.Struct, frozen=True):
    """Stored components and identity of one indexed sample.

    Attributes:
        index: Zero-based sample index within its split or reservation.
        sample_id: Digest of the canonical resolved sample specification.
        record: Indexed member that stores the spec and optional targets.
        image: Rendered RGB image, or member that stores it in an archive index.
    """

    index: int
    sample_id: str
    record: Member
    image: Member | None


class ShardIndex(msgspec.Struct, frozen=True):
    """The ordered sample index for one tar shard.

    Attributes:
        configuration: Hash of the settings used to generate this shard.
        sha256: Expected hexadecimal SHA-256 digest.
        entries: Sample entries in index order.
    """

    configuration: str
    sha256: str
    entries: tuple[Entry, ...]


class ShardManifest(msgspec.Struct, frozen=True):
    """Archive settings, identity, and shard layout.

    Attributes:
        schema: Schema version of the serialized record.
        format: Archive mode with stored samples or replay specifications.
        configuration: Hash of the settings used to generate this archive.
        count: Number of samples in the source or archive.
        split: Name of the sample split.
        subset: Named evaluation reservation, if one is selected.
        shard_size: Maximum number of entries per shard.
        renderer: Renderer version information required for replay.
    """

    schema: Literal[2]
    format: Literal["shard", "spec"]
    configuration: str
    count: int
    split: str
    subset: str | None
    shard_size: int
    renderer: tuple[str, ...]


def shard_paths(root: Path, shard: int) -> tuple[Path, Path]:
    """Return the tar file path and the index path for a numbered shard.

    Args:
        root: Root directory of the source tree, archive, or release.
        shard: Zero-based shard number.

    Returns:
        The tar file path and the index path for a numbered shard.
    """
    return root / f"{shard:06}.tar", root / f"{shard:06}.json"


def read_member(stream: BinaryIO, member: Member) -> bytes:
    """Read and verify one member using its indexed byte range.

    Args:
        stream: Open seekable binary stream for the tar shard.
        member: Indexed byte range and digest for a tar member.

    Returns:
        Verified member bytes.

    Raises:
        ValueError: The member has an invalid byte range or does not match its
            digest.
    """
    if (
        member.offset < tarfile.BLOCKSIZE
        or member.size < 1
        or member.size > 512 * 1024 * 1024
    ):
        raise ValueError("Invalid shard member range")
    stream.seek(member.offset)
    data = stream.read(member.size)
    if len(data) != member.size or byte_sha256(data) != member.sha256:
        raise ValueError("Shard member checksum mismatch")
    return data
