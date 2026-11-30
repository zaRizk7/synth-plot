"""Encode and decode indexed ground truth and deferred target maps.

Use pack_sample for a materialized shard entry and unpack_sample to recreate its
targets on demand.
"""

from __future__ import annotations

import zlib
from abc import ABCMeta
from collections.abc import Iterator, Mapping
from itertools import chain
from math import prod
from typing import Any, Literal

import numpy as np
from msgspec import Struct, StructMeta, field

from ...fields.masks import segmentation
from ...fields.paths import DENSE_FIELDS, nearest_segments
from ...sample.coordinates import Coordinates
from ...sample.records import Instance, Profile, Sample
from ...sample.types import Array
from ..metadata import INSTANCE_ARRAYS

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


type Codec = Literal["raw-zlib", "raw-zlib-v1", "bits-v1", "alpha8-v1", "xor-f32-v1"]


class ArrayRecord(Struct, frozen=True, forbid_unknown_fields=True):
    """Shape, dtype, and compressed bytes for one target array.

    Attributes:
        dtype: Encoded NumPy dtype string.
        shape: Array dimensions in storage order.
        codec: Encoding used before compressing or restoring this field.
        payload: Compressed bytes of the encoded array.
    """

    dtype: str
    shape: tuple[int, ...]
    codec: Codec
    payload: bytes

    @classmethod
    def from_array(
        cls, name: str, array: Array, base: Array | None = None
    ) -> ArrayRecord:
        """Encode native values, packed bits or lossless 8-bit Agg coverage.

        Args:
            name: Target field name, used to select a lossless codec.
            array: Array with the field's original dtype and shape.
            base: Existing data to which the change applies.

        Returns:
            A record that can reconstruct the array without loss.
        """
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
        """Decode a single field and check its representation and length.

        Args:
            base: Existing data to which the change applies.

        Returns:
            The decoded array with its original dtype and shape.

        Raises:
            ValueError: The stored array encoding, shape, or coverage delta is
                invalid.
        """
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


class InstanceRecord(Struct, frozen=True, forbid_unknown_fields=True):
    """Point arrays and attributes needed to restore one chart series.

    Attributes:
        id: One-based series ID within the sample.
        attributes: Additional per-series annotations and provenance.
        observation_count: Number of original observations before dropout.
        arrays: Point and visibility fields keyed by name.
    """

    id: int
    attributes: dict[str, Any]
    observation_count: int
    arrays: dict[str, ArrayRecord]

    @classmethod
    def from_instance(cls, item: Instance) -> InstanceRecord:
        """Store the observations, path, and attributes of an instance.

        Args:
            item: One record or instance to convert.

        Returns:
            The archive representation for the series.
        """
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
        """Restore one instance and reconstruct its data coordinates.

        Args:
            coordinates: Mapping between axis data and image pixels.

        Returns:
            The series instance in image and data coordinates.

        Raises:
            ValueError: A required instance field is missing.
        """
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


class Record(Struct, frozen=True, forbid_unknown_fields=True):
    """Spec bytes and optional ground truth stored for a shard entry.

    Attributes:
        spec: Canonical MessagePack specification bytes.
        profile: Annotation profile used to select generated targets.
        metadata: Sample, renderer, or evaluation metadata.
        coordinates: Coordinate mapping or transform for the sample.
        instances: Stored per-series instance records.
        maps: Target arrays keyed by name.
        dense: Configuration for reconstructing dense geometric targets.
        version: Version of this record or reference format.
        deferred_masks: Mask target names reconstructed when requested.
    """

    spec: bytes
    profile: Profile
    metadata: dict[str, Any] | None = None
    coordinates: Coordinates | None = None
    instances: tuple[InstanceRecord, ...] = ()
    maps: dict[str, ArrayRecord] = field(default_factory=dict)
    dense: tuple[str, ...] = ()
    version: Literal[1, 2] = 2
    deferred_masks: tuple[str, ...] = ()


class _MappingStructMeta(StructMeta, ABCMeta):
    """Combine record fields with the abstract mapping interface."""


class LazyMaps(Struct, Mapping[str, Array], metaclass=_MappingStructMeta):
    """Read-only field mapping that decodes or derives targets on demand.

    Attributes:
        base: Separately stored fields keyed by target name.
        dense: Configuration for reconstructing dense geometric targets.
        instances: Decoded series used to reconstruct fields.
        shape: Array dimensions in storage order.
        profile: Annotation profile used to select generated targets.
        exact: Use exact geometry during reconstruction.
        cache: Arrays decoded or derived during previous accesses.
        deferred_masks: Mask target names reconstructed when requested.
        draw_order: One-based instance IDs in paint order.
        mask_cache: Cached segmentation maps created on first access.
    """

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
        """Return an iterator over the available target names.

        Returns:
            An iterator over the available target names.
        """
        return chain(self.base, self.dense, self.deferred_masks)

    def __len__(self) -> int:
        """Return the number of available targets.

        Returns:
            The number of available targets.
        """
        return len(self.base) + len(self.dense) + len(self.deferred_masks)

    def __contains__(self, key: object) -> bool:
        """Return whether the target name is available without decoding it.

        Args:
            key: Sample seed and index used to derive deterministic streams.

        Returns:
            Whether the target name is available without decoding it.
        """
        return key in self.base or key in self.dense or key in self.deferred_masks

    def __getitem__(self, key: str) -> Array:
        """Return a decoded or derived target array and cache the result.

        Args:
            key: Sample seed and index used to derive deterministic streams.

        Returns:
            A decoded or derived target array and cache the result.
        """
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


def pack_sample(encoded_spec: bytes, profile: Profile, sample: Sample) -> Record:
    """Store the base data needed to reconstruct the requested targets.

    Args:
        encoded_spec: Canonical MessagePack bytes for the resolved sample.
        profile: Controls which targets to compute and return.
        sample: Chart image and its aligned annotations.

    Returns:
        The encoded spec and the fields required to rebuild the sample.
    """
    dense = tuple(
        name for name in DENSE_FIELDS if sample.instances and name in sample.maps
    )
    masks = (
        tuple(sorted(DERIVED_MASKS.intersection(sample.maps)))
        if ("coverage" in sample.maps and "visible_coverage" in sample.maps)
        else ()
    )
    return Record(
        encoded_spec,
        profile,
        sample.metadata,
        sample.coordinates,
        tuple(InstanceRecord.from_instance(item) for item in sample.instances),
        {
            name: ArrayRecord.from_array(name, values, sample.maps.get("coverage"))
            for name, values in sample.maps.items()
            if name not in dense and name not in masks
        },
        dense,
        deferred_masks=masks,
    )


def unpack_sample(record: Record, image: Array, *, exact: bool) -> Sample:
    """Decode stored ground truth and defer the requested derived maps.

    Args:
        record: Typed record or record class used by this operation.
        image: RGB pixel array with the origin at the top left.
        exact: Use the exact geometry path when true.

    Returns:
        The sample with lazy target arrays.

    Raises:
        ValueError: The record has no stored ground truth.
    """
    if record.metadata is None or record.coordinates is None:
        raise ValueError("Missing ground truth")
    instances = [item.instance(record.coordinates) for item in record.instances]
    coverage = record.maps.get("coverage")
    base = coverage.array() if coverage is not None else None
    maps = {
        name: base if name == "coverage" and base is not None else field.array(base)
        for name, field in record.maps.items()
    }
    order = record.metadata.get("draw_order")
    indices = (
        tuple(int(value) - 1 for value in order) if isinstance(order, list) else None
    )
    targets = LazyMaps(
        maps,
        record.dense,
        instances,
        (image.shape[0], image.shape[1]),
        record.profile,
        exact,
        deferred_masks=record.deferred_masks,
        draw_order=indices,
    )
    return Sample(image, instances, targets, record.metadata, record.coordinates)
