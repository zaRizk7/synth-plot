"""Types for predictions, series matches, and robustness measurements."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, Protocol, runtime_checkable

from msgspec import Meta

from ..loading.definition import CoordinateOptions
from ..loading.frames import FrameContext
from ..loading.geometry import Transform
from ..loading.records import SourceRef
from ..sample.types import JSON
from ..utils.assignment.types import Match
from ..utils.metadata import describe_field
from ..utils.types import Array, BoxCoding

type BatchedPredictions[A] = Mapping[str, A | Mapping[int, A]]
type DenseLayout = Literal["spatial_first", "spatial_last"]
type ReferenceReason = Literal[
    "absent",
    "empty",
    "missing_truth_path",
    "multiple_runs",
    "not_a_function",
    "vertical_segment",
    "vertical_time",
]
type _ReferenceSeriesId = Annotated[
    int, describe_field("One-based series ID of the excluded slot.")
]
type _ReferenceReason = Annotated[
    ReferenceReason,
    describe_field("Reason the reference conversion excluded the slot."),
]
type _ReferenceVersion = Annotated[
    Literal[1], describe_field("Version of the reference conversion.")
]
type _ReferenceTarget = Annotated[
    str, describe_field("Name of the dense target used for recovery.")
]
type _ReferenceFailures[R] = Annotated[
    tuple[R, ...], describe_field("Exclusions in ascending series ID order.")
]
type _RecoveredCurves[R] = Annotated[
    R, describe_field("Curve record with one slot per input series.")
]
type _ReferenceThreshold = Annotated[
    float,
    Meta(ge=0, le=1),
    describe_field("Default native mask threshold for reference recovery."),
]
type _HausdorffPercentile = Annotated[
    float, Meta(ge=0, le=100), describe_field("Default directed Hausdorff percentile.")
]
type _ThinTolerance = Annotated[
    float, Meta(ge=0), describe_field("Default thin-mask tolerance in source pixels.")
]
type _PanopticTolerance = Annotated[
    float, Meta(ge=0), describe_field("Default panoptic tolerance in source pixels.")
]
type _PanopticMinF = Annotated[
    float, Meta(gt=0, le=1), describe_field("Minimum tolerance F1 for a mask match.")
]
type _SeriesDistance = Annotated[
    float, Meta(ge=0), describe_field("Maximum series match distance in source pixels.")
]
type _KeypointFraction = Annotated[
    float,
    Meta(ge=0, le=1),
    describe_field("Default fraction of the plot diagonal for keypoints."),
]
type _BreakTolerance = Annotated[
    float,
    Meta(ge=0),
    describe_field("Default break match tolerance along the source path."),
]
type _TickTolerance = Annotated[
    float, Meta(ge=0), describe_field("Default tick center tolerance in source pixels.")
]
type _BoxIoUThresholds = Annotated[
    tuple[Annotated[float, Meta(ge=0, le=1)], ...],
    Meta(min_length=1),
    describe_field("Ordered IoU thresholds for box detection reports."),
]
type _BootstrapDraws = Annotated[
    int,
    Meta(ge=1),
    describe_field("Chart bootstrap resamples of an evaluation report."),
]
type _TruthCount = Annotated[int, describe_field("Eligible truth instances.")]
type _PredictionCount = Annotated[int, describe_field("Eligible predicted instances.")]
type _MatchCount = Annotated[int, describe_field("Matched pairs.")]
type _ErrorTotal = Annotated[
    Array, describe_field("Sum of the eligible errors on the input device.")
]
type _ErrorSize = Annotated[int, describe_field("Eligible error count.")]
type _DetectionScore = Annotated[
    float, describe_field("Confidence score of the prediction.")
]
type _DetectionSlot = Annotated[
    int, describe_field("Original slot of the prediction in its chart.")
]
type _DetectionMatch = Annotated[
    int | None,
    describe_field("Slot of the matched truth instance, or None for a miss."),
]
type _Detections[D] = Annotated[
    tuple[D, ...],
    describe_field("Predictions of the pooled charts. Ties keep this order."),
]
type _KeypointSlots = Annotated[
    dict[int, tuple[int, int]],
    describe_field("Kind and series of each visible keypoint by original slot."),
]
type _KeypointPairs = Annotated[
    list[Match],
    describe_field("Truth slot, prediction slot, and distance of each match."),
]
type _KeypointOffsets = Annotated[
    Array,
    describe_field("(M, 2) predicted minus truth coordinates in match order."),
]
type _PathPoints = Annotated[
    Array, describe_field("Finite (N, 2) points in x-y order on the input device.")
]
type _PathLinks = Annotated[
    Array | None,
    describe_field("Boolean links from each point to the next, if supplied."),
]
type _PathBreaks = Annotated[
    Array | None,
    describe_field("Boolean flags of known gaps between adjacent points, if supplied."),
]
type _SeriesPaths[C] = Annotated[
    dict[int, C], describe_field("Nonempty paths by original series slot.")
]
type _SeriesSlotCount = Annotated[
    int, describe_field("Prediction slots, including absent and empty series.")
]
type _SeriesDistances = Annotated[
    Array | None,
    describe_field(
        "Chamfer distance of each truth path (row) to each predicted path (column). "
        "None when either side has no path."
    ),
]
type _NearestDistances = Annotated[
    Array, describe_field("Distance from each point to the other path.")
]
type _Percentile = Annotated[
    float | None,
    describe_field("Directed percentile to score. None scores the Chamfer mean."),
]
type _DomainError = Annotated[
    Array, describe_field("Integral of the absolute y error over the shared x length.")
]
type _DomainLength = Annotated[Array, describe_field("Linked x length.")]
type _ScoreTotal = Annotated[float, describe_field("Sum of the chart scores.")]
type _ChartCount = Annotated[int, describe_field("Number of scored charts.")]
type _MaskArea = Annotated[
    int, describe_field("Foreground pixel count on eligible cells.")
]
type _MaskIntersection = Annotated[
    int, describe_field("Foreground pixel count shared by both masks.")
]
type _CoveredMaskArea = Annotated[
    int, describe_field("Foreground pixel count within range of the opposite mask.")
]
type _MatchedMaskIoU = Annotated[
    float, describe_field("Sum of intersection over union for the matched pairs.")
]
type _MaskPairs = Annotated[
    list[Match],
    describe_field(
        "Matched truth slot, prediction slot, and intersection over union for each pair."
    ),
]
type _MaskSlot = Annotated[
    int, describe_field("Original slot index of an eligible instance mask.")
]
type _MaskGrid = Annotated[
    Array, describe_field("Boolean foreground grid on the input device.")
]
type _MaskNeighborhood = Annotated[
    Array, describe_field("Boolean grid of cells within tolerance of the mask.")
]
type _PixelBlocks = Annotated[
    tuple[tuple[Array, Array], ...],
    describe_field("Binary targets and confidence scores of each chart."),
]
type _PredictionSource = Annotated[
    SourceRef, describe_field("Identity of the source chart.")
]
type _PredictionTransform = Annotated[
    Transform | None,
    describe_field("Placement of the chart. None uses identity placement."),
]
type _PredictionContext = Annotated[
    FrameContext, describe_field("Original placement and chart coordinate frame.")
]
type _PredictionCanvas = Annotated[
    tuple[int, int] | None,
    describe_field("Padded canvas as (width, height) in output pixels, if known."),
]
type _DenseCanvas = Annotated[
    tuple[int, int], describe_field("Grid canvas as (width, height) in output pixels.")
]
type _DenseValues[A] = Annotated[A, describe_field("Values on the native output grid.")]
type _DensePresent[A] = Annotated[
    bool | A,
    describe_field("Availability of the field or Boolean flags for its series slots."),
]
type _DenseStride = Annotated[
    int, describe_field("Output pixels per cell along each axis.")
]
type _DenseThreshold = Annotated[
    float, describe_field("Inclusive foreground threshold for continuous mask values.")
]
type _DenseLayout = Annotated[
    DenseLayout | None,
    describe_field(
        "Rows and columns on the first or last two axes. None selects the layout "
        "that fits the grid. If both fit, use spatial_last with series flags and "
        "spatial_first without series flags."
    ),
]
type _PredictionDense[D] = Annotated[
    dict[str, D | dict[int, D]],
    describe_field("Dense records by target and optional stride."),
]
type _PredictionRecord[R] = Annotated[
    R | None,
    describe_field("Prediction for this target. None means the target was omitted."),
]
type _PredictionOptions = Annotated[
    CoordinateOptions, describe_field("Declared frame, range, and pixel convention.")
]
type _CurvePoints[A] = Annotated[
    A, describe_field("Curve points in (S, P, 2) series, point, and x-y order.")
]
type _CurvePresent[A] = Annotated[
    A | None,
    describe_field("Boolean series presence of shape (S,). None includes all slots."),
]
type _CurveLinks[A] = Annotated[
    A | None,
    describe_field(
        "Boolean adjacency links of shape (S, P - 1) for nonempty paths, if supplied."
    ),
]
type _KeypointValues[A] = Annotated[A, describe_field("Keypoints in (K, 2) x-y order.")]
type _BoxValues[A] = Annotated[
    A, describe_field("Boxes of shape (B, 4), or (4,) for one box.")
]
type _PredictionValid[A] = Annotated[
    A | None,
    describe_field("Boolean flag for each coordinate slot. None includes all slots."),
]
type _PredictionVisible[A] = Annotated[
    A | None, describe_field("Boolean visibility flag for each keypoint, if supplied.")
]
type _PredictionInFrame[A] = Annotated[
    A | None, describe_field("Boolean image support flag for each box, if supplied.")
]
type _PredictionSeries[A] = Annotated[
    A | None,
    describe_field(
        "Zero-based parent series slot, with -1 for no series, if supplied."
    ),
]
type _OracleSeries[A] = Annotated[
    A | None,
    describe_field(
        "Independent predicted series slots at original truth-box positions."
    ),
]
type _PredictionKind[A] = Annotated[
    A | None,
    describe_field("Integer keypoint kinds in the loader's vocabulary, if supplied."),
]
type _PredictionLabels[A] = Annotated[
    A | None,
    describe_field("Integer box classes in the loader's vocabulary, if supplied."),
]
type _PredictionScores[A] = Annotated[
    A | None,
    describe_field("Confidence for each curve, keypoint, or box, if supplied."),
]
type _PredictionFormat = Annotated[
    BoxCoding, describe_field("Layout of the box coordinates.")
]
type _BoxReference[A] = Annotated[
    A | None,
    describe_field("Reference boxes in xyxy in the prediction frame for box deltas."),
]

type _SeriesPairs = Sequence[tuple[int, int]]
type _EligibleBoxes = tuple[Array, dict[int, int]]
type _Conditions[T] = dict[str, tuple[T, ...]]
type _ScenarioGroups = dict[str, dict[tuple[int, ...], str]]
type _Pairs = Annotated[
    list[JSON],
    describe_field("Ordered paired measurement records."),
]
type _Relative = Annotated[
    dict[str, float],
    describe_field("Eligible scores relative to each clean sample, keyed by ID."),
]
type _Deltas = Annotated[
    list[float],
    describe_field("Paired score differences from the clean chart."),
]
type _Consistency = Annotated[
    list[float],
    describe_field("Per-sample structural similarity values where measured."),
]
type _Flips = Annotated[int, describe_field("Count of paired decisions that changed.")]
type _Destroyed = Annotated[
    int,
    describe_field("Number of views that failed the visibility floor."),
]


@runtime_checkable
class FieldTarget(Protocol):
    """A loaded dense field at one stride."""

    @property
    def target(self) -> object: ...


@runtime_checkable
class PointTarget(Protocol):
    """Loaded curve points of a batch."""

    @property
    def links(self) -> object: ...


@runtime_checkable
class KeypointTarget(Protocol):
    """Loaded keypoints of a batch."""

    @property
    def keypoints(self) -> object: ...


@runtime_checkable
class BoxTarget(Protocol):
    """Loaded boxes of a batch."""

    @property
    def boxes(self) -> object: ...
