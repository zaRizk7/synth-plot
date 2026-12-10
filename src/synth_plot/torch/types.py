"""Field types for padded PyTorch batches."""

from typing import Annotated

import torch

from ..utils.metadata import describe_field

type _Split = Annotated[str, describe_field("Split that the charts were prepared for.")]
type _Image = Annotated[
    torch.Tensor,
    describe_field(
        "Placed RGB images, as an (N, 3, H, W) uint8 tensor. Each chart sits at "
        "the top left, and the bottom and right padding takes the fill colour."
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
type _Fields[T] = Annotated[
    dict[str, T],
    describe_field(
        "Fields that the split loads, in request order, then `series_present` "
        "as an (N, S) bool tensor. Dense fields are keyed by stride. Empty for "
        "a split without fields. A missing field raises a KeyError that names "
        "the split."
    ),
]
type _FieldTarget = Annotated[
    torch.Tensor,
    describe_field(
        "Values to predict on the stride's grid of the canvas. Per-series "
        "fields are (N, S, ..., h, w) and the others (N, h, w, ...). Bool "
        "stays bool, labels are int64, and floats are float32. Zero wherever "
        "it is not supervised."
    ),
]
type _FieldSupervised = Annotated[
    torch.Tensor,
    describe_field(
        "Where the loss counts, as a bool tensor of the target's shape. False "
        "in padding."
    ),
]
type _Keypoints = Annotated[
    torch.Tensor,
    describe_field(
        "Keypoints as x, y in the field's frame, as an (N, K, 2) float64 "
        "tensor. Zero in padding."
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
        "float64 tensor. Zero where a point slot is empty."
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
        "tensor. Zero in padding."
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
