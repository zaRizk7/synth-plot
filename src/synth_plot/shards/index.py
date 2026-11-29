"""Describe shard indexes and verify their member payloads."""

import tarfile
from pathlib import Path
from typing import BinaryIO, Literal

import msgspec

from ..archive_files import byte_sha256

SHARD_SCHEMA: Literal[2] = 2


class Member(msgspec.Struct, frozen=True):
    offset: int
    size: int
    sha256: str


class Entry(msgspec.Struct, frozen=True):
    index: int
    sample_id: str
    record: Member
    image: Member | None


class ShardIndex(msgspec.Struct, frozen=True):
    configuration: str
    sha256: str
    entries: tuple[Entry, ...]


class ShardManifest(msgspec.Struct, frozen=True):
    schema: Literal[2]
    format: Literal["shard", "spec"]
    configuration: str
    count: int
    split: str
    subset: str | None
    shard_size: int
    renderer: tuple[str, ...]


def shard_paths(root: Path, shard: int) -> tuple[Path, Path]:
    return root / f"{shard:06}.tar", root / f"{shard:06}.json"


def read_member(stream: BinaryIO, member: Member) -> bytes:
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
