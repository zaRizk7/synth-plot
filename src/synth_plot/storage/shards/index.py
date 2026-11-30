"""Describe shard indexes and verify their member payloads.

Use read_member for random access. It checks both the indexed byte range and the
member digest.
"""

import tarfile
from pathlib import Path
from typing import BinaryIO, Literal

from msgspec import Struct

from ...sample.types import SampleId, SampleIndex, SplitName, SubsetName
from ...utils.digest import byte_sha256
from .types import (
    _Count,
    _Entries,
    _Format,
    _Image,
    _MemberSha256,
    _Offset,
    _Record,
    _Renderer,
    _Schema,
    _ShardIndexConfiguration,
    _ShardManifestConfiguration,
    _ShardSize,
    _Size,
)

SHARD_SCHEMA: Literal[2] = 2


class Member(Struct, frozen=True):
    """A tar member's byte range and expected digest."""

    offset: _Offset
    size: _Size
    sha256: _MemberSha256


class Entry(Struct, frozen=True):
    """Stored components and identity of one indexed sample."""

    index: SampleIndex
    sample_id: SampleId
    record: _Record[Member]
    image: _Image[Member]


class ShardIndex(Struct, frozen=True):
    """The ordered sample index for one tar shard."""

    configuration: _ShardIndexConfiguration
    sha256: _MemberSha256
    entries: _Entries[Entry]


class ShardManifest(Struct, frozen=True):
    """Archive settings, identity, and shard layout."""

    schema: _Schema
    format: _Format
    configuration: _ShardManifestConfiguration
    count: _Count
    split: SplitName
    subset: SubsetName
    shard_size: _ShardSize
    renderer: _Renderer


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
