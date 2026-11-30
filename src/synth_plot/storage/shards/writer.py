"""Verify and atomically publish complete indexed shards.

Use write_shards to create or resume a dataset. The manifest is ready after all
required shard files have been published.
"""

import os
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from msgspec import DecodeError, to_builtins
from msgspec.json import decode as decode_json
from msgspec.msgpack import encode as encode_msgpack
from PIL import Image

from ...dataset import Generator
from ...spec.records import SEMANTICS_VERSION
from ...spec.replay import make_sample
from ...utils.digest import byte_sha256, file_sha256, identity_digest
from ...utils.workers import ordered_spawn
from ..files import atomic_json, lock_writer
from ..metadata import RENDERER
from .index import (
    SHARD_SCHEMA,
    Entry,
    Member,
    ShardIndex,
    ShardManifest,
    read_member,
    shard_paths,
)
from .records import Record, pack_sample


def _add(archive: tarfile.TarFile, name: str, data: bytes) -> Member:
    """Append a member to the shard and return its indexed byte range.

    Args:
        archive: Path or open archive object to read.
        name: Name of the member inside the tar archive.
        data: Data to transform or write.

    Returns:
        Offset, size, and digest of the written member.
    """
    info = tarfile.TarInfo(name)
    info.size = len(data)
    offset = archive.offset + tarfile.BLOCKSIZE
    archive.addfile(info, BytesIO(data))
    return Member(offset, len(data), byte_sha256(data))


def _current_shard(
    tar: Path, idx: Path, manifest: ShardManifest, first: int, stop: int
) -> bool:
    """Return whether both shard files match the expected index range.

    Args:
        tar: Path to the shard's tar archive.
        idx: Path to the shard's JSON index.
        manifest: Typed sample manifest or shard archive metadata.
        first: First input, or inclusive first index for a shard range.
        stop: Exclusive end of the shard's sample index range.

    Returns:
        Whether both shard files match the expected index range.

    Raises:
        ValueError: Incorrect shard image mode.
    """
    spec_only = manifest.format == "spec"
    try:
        previous = decode_json(idx.read_bytes(), type=ShardIndex)
        if (
            previous.configuration == manifest.configuration
            and tuple(item.index for item in previous.entries)
            == tuple(range(first, stop))
            and previous.sha256 == file_sha256(tar)
        ):
            with tar.open("rb") as archive:
                for entry in previous.entries:
                    if (entry.image is None) != spec_only:
                        raise ValueError("Incorrect shard image mode")
                    read_member(archive, entry.record)
                    if entry.image is not None:
                        read_member(archive, entry.image)
            return True
    except (OSError, ValueError, DecodeError):
        pass
    return False


def _write_entry(
    archive: tarfile.TarFile, generator: Generator, index: int, *, spec_only: bool
) -> Entry:
    """Write the stored components of one sample and return its index entry.

    Args:
        archive: Path or open archive object to read.
        generator: Source that resolves and renders charts by sample index.
        index: Zero-based sample index.
        spec_only: Store replay specs without image and target payloads when
            true.

    Returns:
        Offset records and stable identity of the written sample.
    """
    spec = generator.spec(index)
    identifier = spec.sample_id
    encoded_spec = spec.encode()
    image = None
    if spec_only:
        record = Record(encoded_spec, generator.profile)
    else:
        sample = make_sample(
            spec,
            profile=generator.profile,
            font_assets=generator.space.drawing.font_files,
        )
        with BytesIO() as encoded:
            Image.fromarray(sample.image).save(encoded, format="PNG")
            image = _add(archive, f"{identifier}.png", encoded.getvalue())
        record = pack_sample(encoded_spec, generator.profile, sample)
    ground_truth = _add(archive, f"{identifier}.gt.msgpack", encode_msgpack(record))
    return Entry(index, identifier, ground_truth, image)


def _generate_shard(job: tuple[Generator, Path, int, ShardManifest]) -> None:
    """Write one tar shard and publish its index after validating both files.

    Args:
        job: Args and settings for one worker operation.

    Raises:
        ValueError: The encoded shard exceeds the supported archive limits.
    """
    generator, root, number, manifest = job
    tar, idx = shard_paths(root, number)
    first = number * manifest.shard_size
    stop = min(manifest.count, first + manifest.shard_size)
    if _current_shard(tar, idx, manifest, first, stop):
        return
    with NamedTemporaryFile(dir=root, delete=False) as handle:
        temporary = Path(handle.name)
        handle.close()
        try:
            entries = []
            with tarfile.open(temporary, "w", format=tarfile.USTAR_FORMAT) as archive:
                for index in range(first, stop):
                    try:
                        entries.append(
                            _write_entry(
                                archive,
                                generator,
                                index,
                                spec_only=manifest.format == "spec",
                            )
                        )
                    except (ValueError, OSError, TypeError) as exc:
                        raise ValueError(
                            f"Sample {manifest.split}/{manifest.subset or 'default'}[{index}]: {exc}"
                        ) from exc
            if temporary.stat().st_size > 2 * 1024**3:
                raise ValueError(f"Shard {number} exceeds 2 GiB. Reduce shard size")
            shard = ShardIndex(
                manifest.configuration, file_sha256(temporary), tuple(entries)
            )
            os.replace(temporary, tar)
            atomic_json(idx, to_builtins(shard))
        finally:
            temporary.unlink(missing_ok=True)


def write_shards(
    generator: Generator,
    root: str | Path,
    count: int,
    *,
    workers: int = 1,
    shard_size: int = 64,
    spec_only: bool = False,
) -> None:
    """Write or repair a sharded archive under the archive writer lock.

    Args:
        generator: Source that resolves and renders charts by sample index.
        root: Root directory of the source tree, archive, or release.
        count: Number of samples or observations to process.
        workers: Number of worker processes. Use one for serial execution.
        shard_size: Maximum sample count per shard.
        spec_only: Store replay specs without image and target payloads when
            true.

    Raises:
        ValueError: The settings are incompatible or an existing archive
            differs.
        OSError: The requested tar and index files cannot be written.
    """
    if (
        any(type(value) is not int for value in (count, workers, shard_size))
        or min(workers, shard_size) < 1
        or count < 0
    ):
        raise ValueError(
            "Count must be nonnegative and workers and shard size must be positive"
        )
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    format_name: Literal["spec", "shard"] = "spec" if spec_only else "shard"
    identity = identity_digest(
        [
            SHARD_SCHEMA,
            SEMANTICS_VERSION,
            RENDERER,
            generator.settings(),
            shard_size,
            format_name,
        ]
    )
    manifest = ShardManifest(
        SHARD_SCHEMA,
        format_name,
        identity,
        count,
        generator.split,
        generator.subset,
        shard_size,
        tuple(RENDERER),
    )
    with (root / ".writer.lock").open("a+b") as lock:
        lock_writer(lock)
        if (root / "configuration.json").exists():
            raise ValueError("This directory contains a ZIP archive")
        if manifest_path.exists():
            previous = decode_json(manifest_path.read_bytes(), type=ShardManifest)
            if previous.configuration != identity or count < previous.count:
                raise ValueError(
                    "Cannot change the configuration or shrink a shard archive"
                )
        marker = root / "shard-configuration.json"
        if marker.exists() and marker.read_text(encoding="utf-8") != identity:
            raise ValueError("Archive configuration differs from generator")
        if not marker.exists():
            marker.write_text(identity, encoding="utf-8")
        jobs = (
            (generator, root, number, manifest)
            for number in range((count + shard_size - 1) // shard_size)
        )
        failure = root / "failure.json"
        try:
            for _ in ordered_spawn(_generate_shard, jobs, workers):
                pass
            atomic_json(manifest_path, to_builtins(manifest))
            failure.unlink(missing_ok=True)
        except (ValueError, OSError) as exc:
            atomic_json(failure, {"configuration": identity, "error": str(exc)})
            raise
