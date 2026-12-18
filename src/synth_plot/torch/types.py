"""Field types for padded PyTorch batches, batch keys, and loader options."""

from typing import TYPE_CHECKING, Annotated, Required, TypedDict

import torch

from ..loading.types import ChartKey
from ..sample.coordinates import Coordinates
from ..utils.metadata import describe_field

if TYPE_CHECKING:
    from .batch import BoxBatch, FieldTensor, KeypointBatch, PointBatch

type BatchField = (
    FieldTensor
    | dict[int, FieldTensor]
    | KeypointBatch
    | PointBatch
    | BoxBatch
    | torch.Tensor
    | list[Coordinates]
)
type ChartField = (
    FieldTensor
    | dict[int, FieldTensor]
    | KeypointBatch
    | PointBatch
    | BoxBatch
    | torch.Tensor
    | Coordinates
)
type SeriesField = FieldTensor | dict[int, FieldTensor] | PointBatch
type BatchKeys = list[ChartKey]


class LoaderOptions(TypedDict, total=False):
    """Keyword options of `Loading.loader`, as `build_loader` takes them."""

    batch_size: Required[int]
    workers: int
    seed: str | None
    drop_last: bool
    prefetch_factor: int | None
    pin_memory: bool | None
    rank: int | None
    world_size: int | None
    multiprocessing_context: str | None


type _Split = Annotated[str, describe_field("Split that the charts were prepared for.")]
type _Image = Annotated[
    torch.Tensor,
    describe_field(
        "Placed RGB images, as an (N, 3, H, W) uint8 tensor. Each chart sits at "
        "the top left, and the bottom and right padding takes the fill color."
    ),
]
type _Valid = Annotated[
    torch.Tensor,
    describe_field(
        "Pixels that show each chart, as an (N, H, W) bool tensor. False in "
        "letterbox borders and padding."
    ),
]
type _Transforms[T] = Annotated[
    list[T], describe_field("Placement of each chart, in batch order.")
]
type _Sources[T] = Annotated[
    list[T],
    describe_field("Split, index, and identity of each chart, in batch order."),
]
type _DefinitionFingerprint = Annotated[
    str | None,
    describe_field(
        "Fingerprint of the loader definition that prepared the charts. None "
        "for a record that did not come from `Collate`."
    ),
]
type _Fields[T] = Annotated[
    T,
    describe_field(
        "Fields that the split loads, in request order, then `series_present` "
        "as an (N, S) bool tensor. A dense field with an integer `strides` is "
        "one `FieldTensor`, and one with an array is a table keyed by stride. "
        "`plot_box` is an (N, 4) float64 tensor and `coordinates` a list of "
        "output-pixel `Coordinates`, one per chart. Record coordinates start "
        "as float64, and `Batch.to` converts them. Empty for a split without "
        "fields. A missing field raises a KeyError that names the split."
    ),
]
type _ChartImage = Annotated[
    torch.Tensor,
    describe_field(
        "Placed RGB image, as a (3, H, W) uint8 view of the batch image. It "
        "keeps the batch's padded size until `unpadded()`."
    ),
]
type _ChartValid = Annotated[
    torch.Tensor,
    describe_field("Pixels that show the chart, as an (H, W) bool view."),
]
type _ChartTransform[T] = Annotated[T, describe_field("Placement of the chart.")]
type _ChartSource[T] = Annotated[
    T, describe_field("Split, index, and identity of the chart.")
]
type _ChartFields[T] = Annotated[
    T,
    describe_field(
        "Fields of this chart, as views of the batch fields without the "
        "leading N axis, in the batch's order. `plot_box` is a (4,) view and "
        "`coordinates` is this chart's `Coordinates`. A missing field raises "
        "the same KeyError as the batch."
    ),
]
type _SeriesSlot = Annotated[
    int, describe_field("Index of the series in every per-series array.")
]
type _SeriesFields[T] = Annotated[
    dict[str, T],
    describe_field(
        "The series' view of each loaded per-series map, as one `FieldTensor` "
        "or a table keyed by stride like the chart's field, and its `points` "
        "row, if the split loads them. Views of the chart's fields without "
        "the leading N and S axes."
    ),
]
type _SeriesKeypoints[T] = Annotated[
    T | None,
    describe_field(
        "Keypoints of the series, or None when the split does not load "
        "keypoints. Only present keypoints whose series is this slot."
    ),
]
type _FieldTarget = Annotated[
    torch.Tensor,
    describe_field(
        "Values to predict on the stride's grid of the canvas. In a `Batch`, "
        "per-series fields are (N, S, ..., h, w) and the others (N, h, w, "
        "...). A `Chart` drops the N axis, and a `SeriesView` the S axis too. "
        "Bool stays bool, labels are int64, and floats are float32. Zero "
        "wherever it is not supervised."
    ),
]
type _MaskInstanceValid = Annotated[
    dict[str, dict[int, torch.Tensor]],
    describe_field(
        "Boolean mask eligibility by field and stride. Shape (N, S) in a batch "
        "and (S,) in a chart."
    ),
]
type _FieldValid = Annotated[
    torch.Tensor,
    describe_field(
        "Where the loss counts, as a bool tensor of the target's shape, with "
        "the same leading axes. False in padding."
    ),
]
type _FieldStride = Annotated[
    int,
    describe_field(
        "Output stride of the grid. A chart of H by W pixels has ceil(H / stride) "
        "by ceil(W / stride) cells."
    ),
]
type _Keypoints = Annotated[
    torch.Tensor,
    describe_field(
        "Keypoints as x, y in the field's frame, as an (N, K, 2) float64 "
        "tensor in a `Batch`, and (K, 2) in a `Chart`. A `SeriesView` keeps "
        "the present keypoints of its slot. Zero in padding. `Batch.to` "
        "converts the dtype."
    ),
]
type _KeypointPresent = Annotated[
    torch.Tensor,
    describe_field("Whether each keypoint exists, as an (N, K) bool tensor."),
]
type _KeypointVisible = Annotated[
    torch.Tensor,
    describe_field(
        "Whether each keypoint is drawn and inside its image, as an (N, K) bool tensor."
    ),
]
type _KeypointSeries = Annotated[
    torch.Tensor,
    describe_field(
        "Series slot of each keypoint, as an (N, K) int64 tensor. -1 in padding."
    ),
]
type _KeypointKind = Annotated[
    torch.Tensor,
    describe_field(
        "Index of each keypoint's kind in KEYPOINT_KINDS, as an (N, K) int64 "
        "tensor. -1 in padding."
    ),
]
type _Points = Annotated[
    torch.Tensor,
    describe_field(
        "Observed curve points as x, y in the field's frame, as an (N, S, P, 2) "
        "float64 tensor in a `Batch`. A `Chart` drops the N axis, and a "
        "`SeriesView` the S axis too. Zero where a point slot is empty. "
        "`Batch.to` converts the dtype."
    ),
]
type _PointValid = Annotated[
    torch.Tensor,
    describe_field(
        "Whether each point slot holds a point, as an (N, S, P) bool tensor."
    ),
]
type _PointLinks = Annotated[
    torch.Tensor,
    describe_field(
        "Whether the line was drawn between a point and the next one, as an "
        "(N, S, P - 1) bool tensor, or (N, S, 0) when `links` is false."
    ),
]
type _Boxes = Annotated[
    torch.Tensor,
    describe_field(
        "Boxes in the field's frame and format, as an (N, B, 4) float64 "
        "tensor in a `Batch`, and (B, 4) in a `Chart`. Zero in padding. "
        "`Batch.to` converts the dtype."
    ),
]
type _BoxLabels = Annotated[
    torch.Tensor,
    describe_field(
        "Index of each box's class in the classes, as an (N, B) int64 tensor. "
        "-1 in padding."
    ),
]
type _BoxPresent = Annotated[
    torch.Tensor, describe_field("Whether each box exists, as an (N, B) bool tensor.")
]
type _BoxInFrame = Annotated[
    torch.Tensor,
    describe_field(
        "Whether each box has area inside its placed chart, as an (N, B) bool tensor."
    ),
]
type _BoxSeries = Annotated[
    torch.Tensor,
    describe_field(
        "Series slot of each legend entry, as an (N, B) int64 tensor. -1 for "
        "other boxes and in padding."
    ),
]
