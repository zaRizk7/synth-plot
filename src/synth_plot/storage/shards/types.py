"""Field types for tar shard indexes and ground truth records."""

from typing import Annotated, Any, Literal

from ...sample.types import Array
from ...utils.metadata import describe_field

type _Offset = Annotated[
    int,
    describe_field("Byte offset of the member payload in the tar file."),
]
type _Size = Annotated[int, describe_field("Length of the member payload in bytes.")]
type _MemberSha256 = Annotated[
    str,
    describe_field("Expected hexadecimal SHA-256 digest."),
]
type _Record[T] = Annotated[
    T,
    describe_field("Indexed member that stores the spec and optional targets."),
]
type _Image[T] = Annotated[
    T | None,
    describe_field(
        "Tar member containing the rendered image. None for a spec-only record."
    ),
]
type _ShardIndexConfiguration = Annotated[
    str,
    describe_field("Hash of the settings used to generate this shard."),
]
type _Entries[T] = Annotated[
    tuple[T, ...],
    describe_field("Sample entries in index order."),
]
type _Schema = Annotated[
    Literal[2],
    describe_field("Schema version of the serialized record."),
]
type _Format = Annotated[
    Literal["shard", "spec"],
    describe_field("Archive mode with stored samples or replay specifications."),
]
type _ShardManifestConfiguration = Annotated[
    str,
    describe_field("Hash of the settings used to generate this archive."),
]
type _Count = Annotated[
    int,
    describe_field("Number of samples in the source or archive."),
]
type _ShardSize = Annotated[int, describe_field("Maximum number of entries per shard.")]
type _Renderer = Annotated[
    tuple[str, ...],
    describe_field("Renderer version information required for replay."),
]
type Codec = Literal["raw-zlib", "raw-zlib-v1", "bits-v1", "alpha8-v1", "xor-f32-v1"]
type _Dtype = Annotated[str, describe_field("Encoded NumPy dtype string.")]
type _ArrayRecordShape = Annotated[
    tuple[int, ...],
    describe_field("Array dimensions in storage order."),
]
type _Codec = Annotated[
    Codec,
    describe_field("Encoding used before compressing or restoring this field."),
]
type _Payload = Annotated[
    bytes,
    describe_field("Compressed bytes of the encoded array."),
]
type _Attributes = Annotated[
    dict[str, Any],
    describe_field("Additional per-series annotations and provenance."),
]
type _ObservationCount = Annotated[
    int,
    describe_field("Number of original observations before dropout."),
]
type _Arrays[T] = Annotated[
    dict[str, T],
    describe_field("Point and visibility fields keyed by name."),
]
type _Spec = Annotated[
    bytes,
    describe_field("Canonical MessagePack specification bytes."),
]
type _RecordProfile[T] = Annotated[
    T,
    describe_field("Annotation profile used to select generated targets."),
]
type _Metadata = Annotated[
    dict[str, Any] | None,
    describe_field("Sample, renderer, or evaluation metadata."),
]
type _Coordinates[T] = Annotated[
    T | None,
    describe_field("Coordinate mapping or transform for the sample."),
]
type _RecordInstances[T] = Annotated[
    tuple[T, ...],
    describe_field("Stored per-series instance records."),
]
type _Maps[T] = Annotated[
    dict[str, T],
    describe_field("Target arrays keyed by name."),
]
type _RecordDense = Annotated[
    tuple[str, ...],
    describe_field("Configuration for reconstructing dense geometric targets."),
]
type _Version = Annotated[
    Literal[1, 2],
    describe_field("Version of this record or reference format."),
]
type _RecordDeferredMasks = Annotated[
    tuple[str, ...],
    describe_field("Mask target names reconstructed when requested."),
]
type _Base = Annotated[
    dict[str, Array],
    describe_field("Separately stored fields keyed by target name."),
]
type _LazyMapsInstances[T] = Annotated[
    list[T],
    describe_field("Decoded series used to reconstruct fields."),
]
type _LazyMapsShape = Annotated[
    tuple[int, int],
    describe_field("Array dimensions in storage order."),
]
type _Exact = Annotated[
    bool,
    describe_field("Use exact geometry during reconstruction."),
]
type _Cache = Annotated[
    dict[str, Array] | None,
    describe_field("Arrays decoded or derived during previous accesses."),
]
type _DrawOrder = Annotated[
    tuple[int, ...] | None,
    describe_field("One-based instance IDs in paint order."),
]
type _MaskCache = Annotated[
    dict[str, Array] | None,
    describe_field("Cached segmentation maps created on first access."),
]
