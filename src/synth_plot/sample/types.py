"""Array and annotation value types shared by the sample pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

import numpy as np
from msgspec import Meta
from numpy.typing import NDArray

from ..utils.metadata import describe_field

type Array = NDArray[Any]
type Points = NDArray[np.float64]
type JSON = None | bool | int | float | str | list[JSON] | dict[str, JSON]
type Tier = Literal["observable", "derived", "ambiguous", "privileged"]
type SampleIndex = Annotated[
    int,
    describe_field("Zero-based sample index within its split or reservation."),
]
type SampleId = Annotated[
    str,
    describe_field("Digest of the canonical resolved sample specification."),
]
type SplitName = Annotated[str, describe_field("Name of the sample split.")]
type SubsetName = Annotated[
    str | None,
    describe_field("Named evaluation reservation, if one is selected."),
]
type RootSeed = Annotated[
    str,
    describe_field("Root seed string for deterministic samples."),
]
type ConfigHash = Annotated[
    str,
    describe_field("Digest of the effective generation settings."),
]
type SeriesId = Annotated[int, describe_field("One-based series ID within the sample.")]
type AnnotationDigestVersion = Annotated[
    int, describe_field("Version of the sample annotation fingerprint.")
]
type SampleStep = Annotated[
    float,
    describe_field("Distance in pixels between target path samples."),
]

_AXIS_DEFAULTS: dict[str, Any] = {
    "kind": "linear",
    "knots": (),
    "linthresh": 0.2,
    "power": 1.5,
}
type AxisKind = Annotated[
    Literal[
        "linear", "log", "exponential", "symlog", "custom", "logit", "power", "date"
    ],
    Meta(
        extra={"description": "Name of the axis transform."},
        extra_json_schema={"default": _AXIS_DEFAULTS["kind"]},
    ),
]
type ScaleKnots = Annotated[
    tuple[tuple[float, float], ...],
    Meta(
        extra={
            "description": "Pairs of increasing input and output coordinates for a custom scale."
        },
        extra_json_schema={"default": _AXIS_DEFAULTS["knots"]},
    ),
]
type SymLogThreshold = Annotated[
    float,
    Meta(
        extra={
            "description": "Extent of the linear region for the symmetric log scale."
        },
        extra_json_schema={"default": _AXIS_DEFAULTS["linthresh"]},
    ),
]
type ScalePower = Annotated[
    float,
    Meta(
        extra={"description": "Exponent for the power scale."},
        extra_json_schema={"default": _AXIS_DEFAULTS["power"]},
    ),
]
type _X[T] = Annotated[T, describe_field("Scale for x data coordinates.")]
type _Y[T] = Annotated[T, describe_field("Scale for y data coordinates.")]
type _Scale = Annotated[
    tuple[float, float],
    describe_field("Signed pixel scales for the transformed x and y axes."),
]
type _Offset = Annotated[
    tuple[float, float],
    describe_field("Pixel offsets added after scaling the transformed axes."),
]
type _PlotBounds = Annotated[
    tuple[float, float, float, float] | None,
    describe_field(
        "Plot edges in left, bottom, right, top order. None if unavailable."
    ),
]
type _PreciseLogit = Annotated[
    bool, describe_field("Use the stable inverse for logit coordinate transforms.")
]
type _Points = Annotated[bool, describe_field("Include continuous point clouds.")]
type _Anatomy = Annotated[
    bool,
    describe_field("Include native chart anatomy and artist bounds."),
]
type _Mathematics = Annotated[
    bool,
    describe_field("Include the latent expression and its analysis."),
]
type _Masks = Annotated[bool, describe_field("Include rendered segmentation targets.")]
type _Fields = Annotated[bool, describe_field("Include geometric target fields.")]
type _FieldRadius = Annotated[
    float,
    describe_field("Maximum field distance from a path in pixels."),
]
type _Landmarks = Annotated[
    bool,
    describe_field("Include visible endpoints and extrema."),
]
type _AffinitySteps = Annotated[
    tuple[tuple[int, int], ...],
    describe_field("Pixel displacements as (dx, dy) for the affinity fields."),
]
type _LandmarkSigma = Annotated[
    float,
    describe_field("Gaussian standard deviation in pixels for landmark heatmaps."),
]
type _Targets = Annotated[
    tuple[str, ...] | None,
    describe_field("Explicit target names, if used instead of the feature flags."),
]
type _Tiers = Annotated[
    tuple[Tier, ...] | None,
    describe_field("Annotation tiers selected for output, if specified."),
]
type _ObservationsData = Annotated[
    Points,
    describe_field("Original observation positions in data coordinates."),
]
type _ObservationsImage = Annotated[
    Points,
    describe_field("Original observation positions in top-left image coordinates."),
]
type _Observed = Annotated[
    NDArray[np.bool_],
    describe_field("Boolean flags for measurements that remain after dropout."),
]
type _PathData = Annotated[
    Points,
    describe_field("Resampled native path in data coordinates."),
]
type _PathImage = Annotated[
    Points,
    describe_field("Resampled native path in top-left image coordinates."),
]
type _Edges = Annotated[
    NDArray[np.int64],
    describe_field("Index pairs that connect consecutive retained path points."),
]
type _Visible = Annotated[
    NDArray[np.bool_],
    describe_field("Boolean flags for path points visible in the rendered chart."),
]
type _Clipped = Annotated[
    NDArray[np.bool_],
    describe_field("Boolean flags for path points outside the plot limits."),
]
type _Ambiguous = Annotated[
    NDArray[np.bool_],
    describe_field("Boolean flags for path points shared by multiple series."),
]
type _Visibility = Annotated[
    NDArray[np.float32],
    describe_field("Fraction of each path point visible after foreground coverage."),
]
type _ObservationCount = Annotated[
    int,
    describe_field("Number of original observations before dropout."),
]
type _Attributes = Annotated[
    dict[str, JSON],
    describe_field("Additional per-series annotations and provenance."),
]
type _Image = Annotated[
    NDArray[np.uint8],
    describe_field("RGB image array in (height, width, channel) order."),
]
type _Instances[T] = Annotated[
    list[T],
    describe_field("Series instances in original series index order."),
]
type _Maps = Annotated[
    Mapping[str, Array],
    describe_field("Target arrays keyed by name."),
]
type _Metadata = Annotated[
    dict[str, JSON],
    describe_field("Sample, renderer, or evaluation metadata."),
]
type _Coordinates[T] = Annotated[
    T,
    describe_field("Coordinate mapping or transform for the sample."),
]


type _TargetPaths[T] = Annotated[
    list[T] | None, describe_field("Paths retained for dense target transforms.")
]
type _TargetCoverage = Annotated[
    Array | None, describe_field("Coverage retained for occlusion transforms.")
]
type _TargetProfile[T] = Annotated[
    T | None, describe_field("Field settings used to derive transformed targets.")
]
