"""Field types for the loader definition, placement, and coordinate frames."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Literal

from msgspec import Meta

from ..sample.types import Box
from ..utils.metadata import describe_field

if TYPE_CHECKING:
    from .definition import (
        BoxOptions,
        KeypointOptions,
        MapOptions,
        PlotBoxOptions,
        PointOptions,
    )

type FrameName = Literal[
    "pixels", "source_pixels", "image", "canvas", "plot_area", "centered", "data"
]
type BoxFormat = Literal["xyxy", "xywh", "cxcywh"]
type EmptyPolicy = Literal["negative", "ignore"]
type Options = MapOptions | KeypointOptions | PointOptions | BoxOptions | PlotBoxOptions

type _Width = Annotated[int, Meta(ge=1), describe_field("Width in pixels.")]
type _Height = Annotated[int, Meta(ge=1), describe_field("Height in pixels.")]
type _Mode = Annotated[
    Literal["none", "resize", "letterbox", "shorter_side"],
    describe_field(
        "How a chart fits the output size: keep its size, stretch to the size, "
        "fit inside it and pad, or scale the shorter side with the longer capped."
    ),
]
type _Sizes[T] = Annotated[
    tuple[T, ...],
    Meta(min_length=1),
    describe_field(
        "Output sizes to choose from. A split other than train inherits the "
        "first shared size unless its own geometry sets a size list."
    ),
]
type _Weights = Annotated[
    tuple[Annotated[float, Meta(gt=0)], ...],
    describe_field("Probability of each size, in size order. The weights sum to one."),
]
type _Choose = Annotated[
    Literal["batch", "chart", "aspect"],
    describe_field(
        "When a size is drawn: once per batch, once per chart, or per group of "
        "charts with a similar aspect ratio."
    ),
]
type _Align = Annotated[
    Literal["center", "top_left"],
    describe_field("Where a letterboxed chart sits in the output size."),
]
type _PadMultiple = Annotated[
    int,
    Meta(ge=1),
    describe_field("Padded batch sides are multiples of this, in pixels."),
]
type _Channel = Annotated[int, Meta(ge=0, le=255)]
type _Fill = Annotated[
    tuple[_Channel, _Channel, _Channel],
    describe_field("RGB color of padding, from 0 to 255."),
]
type _Stride = Annotated[int, Meta(ge=1)]
type _Strides = Annotated[
    _Stride | Annotated[tuple[_Stride, ...], Meta(min_length=1)],
    describe_field(
        "Output strides. An integer s gives one field of ceil(H / s) by ceil(W / s) "
        "pixels. An array of distinct strides gives a table of fields keyed by "
        "stride, in that order, even for one stride."
    ),
]
type _Threshold = Annotated[
    Annotated[float, Meta(ge=0, lt=1)] | None,
    describe_field(
        "Coverage above which a Boolean or label pixel counts as ink. "
        "None for fields that do not threshold coverage."
    ),
]
type _Radius = Annotated[
    Annotated[float, Meta(gt=0)] | None,
    describe_field(
        "Distance limit from each path, in pixels of the stride's grid. "
        "None for fields without a distance limit."
    ),
]
type _Steps = Annotated[
    tuple[tuple[int, int], ...] | None,
    describe_field(
        "Neighbor offsets as (dx, dy) pairs in pixels of the stride's grid. "
        "None for fields other than affinity."
    ),
]
type _Sigma = Annotated[
    Annotated[float, Meta(gt=0)] | None,
    describe_field(
        "Gaussian spread of each keypoint, in pixels of the stride's grid. "
        "None for fields other than landmark_heatmap."
    ),
]
type _Empty = Annotated[
    EmptyPolicy | None,
    describe_field(
        "Supervise a heatmap channel without a keypoint as zero, or leave it "
        "unsupervised. None for fields other than landmark_heatmap."
    ),
]
type _Frame = Annotated[
    FrameName,
    describe_field(
        "Coordinate frame: output pixels, source pixels, the placed image, the "
        "padded batch canvas, the plot area with y up, the plot center, or data units."
    ),
]
type _Range = Annotated[
    Literal["unit", "signed"],
    describe_field(
        "Range of a normalized frame. `unit` gives 0 to 1, or -0.5 to 0.5 in "
        "the `centered` frame, and `signed` gives -1 to 1."
    ),
]
type _Pixel = Annotated[
    Literal["edges", "centers"],
    describe_field(
        "Pixel convention, as in grid_sample: values at pixel edges, or at pixel "
        "centers (align_corners=True)."
    ),
]
type _Count = Annotated[int, Meta(ge=1), describe_field("Most points kept per series.")]
type _Links = Annotated[
    bool,
    describe_field("Mark whether the curve joins each pair of neighboring points."),
]
type _Source = Annotated[
    Literal["observations"],
    describe_field("Where points come from: the observed data points of each series."),
]
type _Classes = Annotated[
    tuple[str, ...],
    describe_field("Box classes to load, in label order. Labels index this list."),
]
type _Format = Annotated[
    BoxFormat,
    describe_field(
        "Box layout: corners, corner and size, or center and size, in that order."
    ),
]
type _Clip = Annotated[
    bool, describe_field("Clip boxes to the placed chart in the output.")
]
type _Add = Annotated[
    tuple[str, ...],
    describe_field("Fields this split loads in addition to the shared fields."),
]
type _Remove = Annotated[
    tuple[str, ...],
    describe_field("Shared fields this split does not load."),
]
type _SplitGeometry[T] = Annotated[
    T | None,
    describe_field("Geometry of this split, or None to use the shared rule."),
]
type _Fields = Annotated[
    tuple[str, ...],
    describe_field("Fields every split loads, in order. The predict split loads none."),
]
type _Geometry[T] = Annotated[
    T, describe_field("Placement of each chart in the output image.")
]
type _Options[T] = Annotated[
    Mapping[str, T],
    describe_field(
        "Options of every field that takes them, keyed by field name. Read-only."
    ),
]
type _Splits[T] = Annotated[
    Mapping[str, T],
    describe_field("Changes for named splits, keyed by split name. Read-only."),
]
type _Warp[T] = Annotated[
    T,
    describe_field(
        "Mapping from source pixels to output pixels, with the output size."
    ),
]
type _SourceSize = Annotated[
    tuple[int, int], describe_field("Source chart width and height in pixels.")
]
type _Transform[T] = Annotated[
    T, describe_field("Placement of the chart in the output image.")
]
type _PlotBox = Annotated[
    Box | None,
    describe_field(
        "Plot area edges in output pixels, in left, top, right, bottom order. "
        "None if the chart has no plot area."
    ),
]
type _FrameCoordinates[T] = Annotated[
    T, describe_field("Mapping between data units and output pixels.")
]
type _Canvas = Annotated[
    tuple[int, int] | None,
    describe_field("Padded batch width and height in pixels. None outside a batch."),
]
