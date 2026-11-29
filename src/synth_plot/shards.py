"""Read and write indexed tar shards for online-equivalent sample access."""

from __future__ import annotations

import hashlib
import os
import tarfile
import zlib
from abc import ABCMeta
from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from itertools import chain
from math import prod
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, BinaryIO, Literal

import msgspec
import numpy as np
from PIL import Image

from .dataset import Generator
from .fields import nearest_segments, segmentation
from .font_assets import FontRegistry
from .model import Array, Coordinates, Instance, Profile, Sample
from .sampling import digest
from .spec import SEMANTICS_VERSION, SampleSpec, make_sample
from .storage import INSTANCE_ARRAYS, RENDERER, _atomic_json, _lock_writer

SHARD_SCHEMA: Literal[2] = 2
DENSE_FIELDS = ("distance", "offset", "tangent", "field_instance", "affinity")
DERIVED_MASKS = frozenset(
    (
        "amodal",
        "multilabel",
        "visible_multilabel",
        "ambiguous",
        "occluded_coverage",
        "soft",
        "binary",
        "semantic",
        "instance",
        "panoptic",
    )
)
_BASE_INSTANCE_ARRAYS = frozenset(INSTANCE_ARRAYS) - {"path_data"}
_DTYPE_NAMES = ("bool", "uint8", "uint16", "uint32", "int64", "float32", "float64")


Codec = Literal["raw-zlib", "raw-zlib-v1", "bits-v1", "alpha8-v1", "xor-f32-v1"]


class ArrayRecord(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    dtype: str
    shape: tuple[int, ...]
    codec: Codec
    payload: bytes

    @classmethod
    def from_array(
        cls, name: str, array: Array, base: Array | None = None
    ) -> ArrayRecord:
        """Encode native values, packed bits or lossless 8-bit Agg coverage."""
        codec: Codec = "raw-zlib-v1"
        encoded = array
        if array.dtype == np.bool_:
            codec = "bits-v1"
            encoded = np.packbits(array, bitorder="little")
        elif name in ("coverage", "geometric_coverage") and array.dtype == np.float32:
            alpha = np.rint(array * 255).astype(np.uint8)
            if np.array_equal(alpha.astype(np.float32) / 255, array):
                codec = "alpha8-v1"
                encoded = alpha
        payload = zlib.compress(encoded.tobytes())
        if (
            base is not None
            and name in ("visible_coverage", "geometric_coverage")
            and base.dtype == array.dtype == np.float32
            and base.shape == array.shape
        ):
            delta = base.view(np.uint32) ^ array.view(np.uint32)
            compressed = zlib.compress(delta.tobytes())
            if len(compressed) < len(payload):
                codec, payload = "xor-f32-v1", compressed
        return cls(array.dtype.str, array.shape, codec, payload)

    def array(self, base: Array | None = None) -> Array:
        """Decode a single field and check its representation and length."""
        dtype = np.dtype(self.dtype)
        if (
            dtype.name not in _DTYPE_NAMES
            or not self.shape
            or any(size < 0 for size in self.shape)
        ):
            raise ValueError("Invalid array type or shape")
        cells = prod(self.shape)
        if self.codec == "bits-v1":
            if dtype != np.bool_:
                raise ValueError("Packed bits require a Boolean array")
            size = (cells + 7) // 8
        elif self.codec == "alpha8-v1":
            if dtype != np.float32:
                raise ValueError("Packed coverage requires a float32 array")
            size = cells
        else:
            size = cells * dtype.itemsize
        if size > 512 * 1024 * 1024:
            raise ValueError("Stored field exceeds the decoder limit")
        inflater = zlib.decompressobj()
        decoded = inflater.decompress(self.payload, size + 1)
        if len(decoded) != size or not inflater.eof or inflater.unused_data:
            raise ValueError("Invalid compressed field length")
        if self.codec == "bits-v1":
            packed = np.frombuffer(decoded, dtype=np.uint8)
            return (
                np.unpackbits(packed, count=cells, bitorder="little")
                .astype(bool)
                .reshape(self.shape)
            )
        if self.codec == "alpha8-v1":
            return (
                np.frombuffer(decoded, dtype=np.uint8).astype(np.float32) / 255
            ).reshape(self.shape)
        if self.codec == "xor-f32-v1":
            if (
                base is None
                or dtype != np.float32
                or base.dtype != dtype
                or base.shape != self.shape
            ):
                raise ValueError("A coverage delta requires matching base coverage")
            difference = np.frombuffer(decoded, dtype=np.uint32).reshape(self.shape)
            return (difference ^ base.view(np.uint32)).view(np.float32)
        return np.frombuffer(decoded, dtype=dtype).copy().reshape(self.shape)


class InstanceRecord(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    id: int
    attributes: dict[str, Any]
    observation_count: int
    arrays: dict[str, ArrayRecord]

    @classmethod
    def from_instance(cls, item: Instance) -> InstanceRecord:
        return cls(
            item.id,
            item.attributes,
            item.observation_count,
            {
                name: ArrayRecord.from_array(name, getattr(item, name))
                for name in INSTANCE_ARRAYS
                if name != "path_data"
            },
        )

    def instance(self, coordinates: Coordinates) -> Instance:
        arrays = self.arrays
        if set(arrays) - {"path_data"} != _BASE_INSTANCE_ARRAYS:
            raise ValueError("Invalid instance fields in shard")
        decoded = {name: value.array() for name, value in arrays.items()}
        if "path_data" not in decoded:
            decoded["path_data"] = coordinates.to_data(decoded["path_image"])
        return Instance(
            id=self.id,
            attributes=self.attributes,
            observation_count=self.observation_count,
            **decoded,
        )


class Record(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    spec: bytes
    profile: Profile
    metadata: dict[str, Any] | None = None
    coordinates: Coordinates | None = None
    instances: tuple[InstanceRecord, ...] = ()
    maps: dict[str, ArrayRecord] = msgspec.field(default_factory=dict)
    dense: tuple[str, ...] = ()
    version: Literal[1, 2] = 2
    deferred_masks: tuple[str, ...] = ()


class _MappingStructMeta(msgspec.StructMeta, ABCMeta):
    """Combine record fields with the abstract mapping interface."""


class LazyMaps(msgspec.Struct, Mapping[str, Array], metaclass=_MappingStructMeta):
    base: dict[str, Array]
    dense: tuple[str, ...]
    instances: list[Instance]
    shape: tuple[int, int]
    profile: Profile
    exact: bool
    cache: dict[str, Array] | None = None
    deferred_masks: tuple[str, ...] = ()
    draw_order: tuple[int, ...] | None = None
    mask_cache: dict[str, Array] | None = None

    def __iter__(self) -> Iterator[str]:
        return chain(self.base, self.dense, self.deferred_masks)

    def __len__(self) -> int:
        return len(self.base) + len(self.dense) + len(self.deferred_masks)

    def __contains__(self, key: object) -> bool:
        return key in self.base or key in self.dense or key in self.deferred_masks

    def __getitem__(self, key: str) -> Array:
        if key in self.deferred_masks:
            if self.mask_cache is None:
                self.mask_cache = segmentation(
                    self.base["coverage"],
                    self.base["visible_coverage"],
                    set(self.deferred_masks),
                    self.draw_order,
                )
            return self.mask_cache[key]
        if key not in self.dense:
            return self.base[key]
        if self.cache is None:
            computed = nearest_segments(
                self.instances,
                self.shape,
                self.profile.field_radius,
                self.profile.affinity_steps,
                exact=self.exact,
            )
            self.cache = {name: computed[name] for name in self.dense}
        return self.cache[key]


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


def _paths(root: Path, shard: int) -> tuple[Path, Path]:
    return root / f"{shard:06}.tar", root / f"{shard:06}.json"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _tar_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _add(archive: tarfile.TarFile, name: str, data: bytes) -> Member:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    offset = archive.offset + tarfile.BLOCKSIZE
    archive.addfile(info, BytesIO(data))
    return Member(offset, len(data), _sha256(data))


def _generate_shard(job: tuple[Generator, Path, int, ShardManifest]) -> None:
    generator, root, number, manifest = job
    tar, idx = _paths(root, number)
    first = number * manifest.shard_size
    stop = min(manifest.count, first + manifest.shard_size)
    spec_only = manifest.format == "spec"
    try:
        previous = msgspec.json.decode(idx.read_bytes(), type=ShardIndex)
        if (
            previous.configuration == manifest.configuration
            and tuple(item.index for item in previous.entries)
            == tuple(range(first, stop))
            and previous.sha256 == _tar_hash(tar)
        ):
            with tar.open("rb") as archive:
                for entry in previous.entries:
                    if (entry.image is None) != spec_only:
                        raise ValueError("Incorrect shard image mode")
                    _read_member(archive, entry.record)
                    if entry.image is not None:
                        _read_member(archive, entry.image)
            return
    except (OSError, ValueError, msgspec.DecodeError):
        pass
    with NamedTemporaryFile(dir=root, delete=False) as handle:
        temporary = Path(handle.name)
        handle.close()
        try:
            entries = []
            with tarfile.open(temporary, "w", format=tarfile.USTAR_FORMAT) as archive:
                for index in range(first, stop):
                    try:
                        spec = generator.spec(index)
                        identifier = spec.sample_id
                        image = None
                        record = Record(spec.encode(), generator.profile)
                        if not spec_only:
                            sample = make_sample(
                                spec,
                                profile=generator.profile,
                                font_assets=generator.space.drawing.font_files,
                            )
                            with BytesIO() as encoded:
                                Image.fromarray(sample.image).save(
                                    encoded, format="PNG"
                                )
                                image = _add(
                                    archive, f"{identifier}.png", encoded.getvalue()
                                )
                            dense = tuple(
                                name
                                for name in DENSE_FIELDS
                                if sample.instances and name in sample.maps
                            )
                            masks = (
                                tuple(sorted(DERIVED_MASKS.intersection(sample.maps)))
                                if (
                                    "coverage" in sample.maps
                                    and "visible_coverage" in sample.maps
                                )
                                else ()
                            )
                            record = Record(
                                spec.encode(),
                                generator.profile,
                                sample.metadata,
                                sample.coordinates,
                                tuple(
                                    InstanceRecord.from_instance(item)
                                    for item in sample.instances
                                ),
                                {
                                    name: ArrayRecord.from_array(
                                        name, values, sample.maps.get("coverage")
                                    )
                                    for name, values in sample.maps.items()
                                    if name not in dense and name not in masks
                                },
                                dense,
                                deferred_masks=masks,
                            )
                        ground_truth = _add(
                            archive,
                            f"{identifier}.gt.msgpack",
                            msgspec.msgpack.encode(record),
                        )
                        entries.append(Entry(index, identifier, ground_truth, image))
                    except (ValueError, OSError, TypeError) as exc:
                        raise ValueError(
                            f"Sample {manifest.split}/{manifest.subset or 'default'}[{index}]: {exc}"
                        ) from exc
            if temporary.stat().st_size > 2 * 1024**3:
                raise ValueError(f"Shard {number} exceeds 2 GiB. Reduce shard size")
            shard = ShardIndex(
                manifest.configuration, _tar_hash(temporary), tuple(entries)
            )
            os.replace(temporary, tar)
            _atomic_json(idx, msgspec.to_builtins(shard))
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
    """Write or repair a sharded archive under the archive writer lock."""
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
    identity = digest(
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
        _lock_writer(lock)
        if (root / "configuration.json").exists():
            raise ValueError("This directory contains a ZIP archive")
        if manifest_path.exists():
            previous = msgspec.json.decode(
                manifest_path.read_bytes(), type=ShardManifest
            )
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
            if workers == 1:
                for job in jobs:
                    _generate_shard(job)
            else:
                with ProcessPoolExecutor(
                    max_workers=workers, mp_context=get_context("spawn")
                ) as executor:
                    for _ in executor.map(_generate_shard, jobs):
                        pass
            _atomic_json(manifest_path, msgspec.to_builtins(manifest))
            failure.unlink(missing_ok=True)
        except (ValueError, OSError) as exc:
            _atomic_json(failure, {"configuration": identity, "error": str(exc)})
            raise


def _read_member(stream: BinaryIO, member: Member) -> bytes:
    if (
        member.offset < tarfile.BLOCKSIZE
        or member.size < 1
        or member.size > 512 * 1024 * 1024
    ):
        raise ValueError("Invalid shard member range")
    stream.seek(member.offset)
    data = stream.read(member.size)
    if len(data) != member.size or _sha256(data) != member.sha256:
        raise ValueError("Shard member checksum mismatch")
    return data


class ShardArchive:
    def __init__(self, root: Path, *, font_assets: FontRegistry | None = None) -> None:
        self.font_assets = dict(font_assets or {})
        self.root = root.resolve()
        self.manifest = msgspec.json.decode(
            (root / "manifest.json").read_bytes(), type=ShardManifest
        )
        self.split = self.manifest.split
        if self.manifest.count < 0 or self.manifest.shard_size < 1:
            raise ValueError("Invalid shard manifest count or size")
        if self.manifest.format == "spec" and self.manifest.renderer != tuple(RENDERER):
            raise ValueError("Spec archive requires its original renderer environment")

    def __len__(self) -> int:
        return self.manifest.count

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < len(self):
            raise IndexError(index)
        ordinal, slot = divmod(index, self.manifest.shard_size)
        tar, idx = _paths(self.root, ordinal)
        table = msgspec.json.decode(idx.read_bytes(), type=ShardIndex)
        if table.configuration != self.manifest.configuration or slot >= len(
            table.entries
        ):
            raise ValueError(f"Invalid shard index for sample {index}")
        entry = table.entries[slot]
        if entry.index != index or (entry.image is None) != (
            self.manifest.format == "spec"
        ):
            raise ValueError(f"Invalid shard entry for sample {index}")
        with tar.open("rb") as archive:
            record = msgspec.msgpack.decode(
                _read_member(archive, entry.record), type=Record
            )
            spec = msgspec.msgpack.decode(record.spec, type=SampleSpec)
            if (spec.sample_id, spec.split, spec.subset, spec.index) != (
                entry.sample_id,
                self.split,
                self.manifest.subset,
                index,
            ):
                raise ValueError(f"Shard sample identity mismatch at {index}")
            if entry.image is None:
                return make_sample(
                    spec, profile=record.profile, font_assets=self.font_assets
                )
            if (
                record.metadata is None
                or record.coordinates is None
                or record.metadata.get("sample_id") != entry.sample_id
            ):
                raise ValueError(f"Missing or mismatched ground truth at {index}")
            with Image.open(BytesIO(_read_member(archive, entry.image))) as decoded:
                image = np.array(decoded.convert("RGB"))
        instances = [item.instance(record.coordinates) for item in record.instances]
        coverage = record.maps.get("coverage")
        base = coverage.array() if coverage is not None else None
        maps = {
            name: base if name == "coverage" and base is not None else field.array(base)
            for name, field in record.maps.items()
        }
        order = record.metadata.get("draw_order")
        indices = (
            tuple(int(value) - 1 for value in order)
            if isinstance(order, list)
            else None
        )
        targets = LazyMaps(
            maps,
            record.dense,
            instances,
            (image.shape[0], image.shape[1]),
            record.profile,
            spec.semantics_version > "0.1",
            deferred_masks=record.deferred_masks,
            draw_order=indices,
        )
        return Sample(image, instances, targets, record.metadata, record.coordinates)
