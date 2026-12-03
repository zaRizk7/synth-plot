"""Field types for split quotas, manifests, and training references."""

from typing import Annotated

from ..utils.metadata import describe_field

type _Subset = Annotated[
    str,
    describe_field("Named evaluation reservation, if one is selected."),
]
type _SchemaVersion = Annotated[
    str,
    describe_field("Version of the sample specification fields."),
]
type _SemanticsVersion = Annotated[
    str,
    describe_field("Version of rendering and target generation behavior."),
]
type _SpecDigest = Annotated[
    str,
    describe_field("Digest of the canonical encoded specification."),
]
type _ImageDigest = Annotated[
    str,
    describe_field("Digest of the decoded RGB pixel bytes."),
]
type _AnnotationDigest = Annotated[
    str,
    describe_field("Digest of the sample's annotation data."),
]
type _Provenance = Annotated[
    str,
    describe_field("Expression digest or constraints on its allowed hash buckets."),
]
type _Geometry = Annotated[
    str,
    describe_field("Fingerprint of observed positions and path connections."),
]
type _Groups = Annotated[
    dict[str, str],
    describe_field(
        "Fingerprints for expression structure, function shape, and layout."
    ),
]
type _Features = Annotated[
    dict[str, str],
    describe_field("Categorical features used in split association checks."),
]
type _PerceptualHash = Annotated[
    int,
    describe_field("Perceptual fingerprint for near-duplicate image checks."),
]
type _Shortcuts = Annotated[
    dict[str, float],
    describe_field("Metrics for simple image-only or layout-only baselines."),
]
type _RootSeed = Annotated[
    str,
    describe_field("Root seed used to resolve samples in the manifest."),
]
type _ReleaseConfigHash = Annotated[
    str | None,
    describe_field("Digest of the effective release configuration, if bound."),
]
type _Selectors = Annotated[
    tuple[str, ...],
    describe_field("Evaluation selectors used to build the manifest."),
]
type _Samples[T] = Annotated[
    tuple[T, ...],
    describe_field("Sample rows in manifest order."),
]
type _MerkleRoot = Annotated[
    str,
    describe_field("Digest of the ordered sample rows and manifest header."),
]
type _ParentHash = Annotated[
    str | None,
    describe_field("Root of the source manifest, if this is a selected subset."),
]
type _Near = Annotated[
    dict[str, object],
    describe_field("Settings applied to the near severity of this shift."),
]
type _Far = Annotated[
    dict[str, object],
    describe_field("Settings applied to the far severity of this shift."),
]
type _NearCases = Annotated[
    tuple[dict[str, object], ...],
    describe_field("Additional overrides cycled through the near reservation."),
]
type _FarCases = Annotated[
    tuple[dict[str, object], ...],
    describe_field("Additional overrides cycled through the far reservation."),
]
type _Salt = Annotated[
    str,
    describe_field("Stable salt used to separate provenance groups."),
]
type _Buckets = Annotated[
    int,
    describe_field("Number of buckets in the provenance hash partition."),
]
type _Quotas = Annotated[
    dict[str, int],
    describe_field("Explicit sample count overrides keyed by subset."),
]
type _Variant[T] = Annotated[
    dict[str, T],
    describe_field("Shift overrides keyed by evaluation axis."),
]
type _Name = Annotated[str, describe_field("Fully qualified evaluation namespace.")]
type _Split = Annotated[str, describe_field("Parent split name.")]
type _Count = Annotated[int, describe_field("Default sample quota for the namespace.")]
type _Axes = Annotated[
    tuple[str, ...],
    describe_field("Shift axes that define the evaluation condition."),
]
type _Severity = Annotated[
    str | None,
    describe_field("Shift distance, either near or far. None for an unshifted subset."),
]
type _Categories = Annotated[
    tuple[str, ...],
    describe_field("Categorical features in reference order."),
]
type _Numbers = Annotated[
    tuple[float, ...],
    describe_field("Normalized numeric features in reference order."),
]
type _Version = Annotated[
    int,
    describe_field("Version of this record or reference format."),
]
type _Seed = Annotated[
    str,
    describe_field("Root seed used to resolve the fixed training features."),
]
type _SpecHashes = Annotated[
    tuple[str, ...],
    describe_field("Stored spec digests in the same order as the reference rows."),
]
type _Rows[T] = Annotated[
    tuple[T, ...],
    describe_field("Training feature rows in their stored order."),
]


type EvaluationVersion = Annotated[
    int, describe_field("Version of the evaluation reservation policy.")
]


type ComplexityLevels = Annotated[
    dict[str, int],
    describe_field("Reserved difficulty level for each evaluation split."),
]
