"""Field types for sample addresses, scenes, curves, and expressions."""

from collections.abc import Callable
from typing import Annotated

import numpy as np

from ..sample.types import Points
from ..utils.metadata import describe_field

type _Style = Annotated[str, describe_field("Chart style preset name.")]
type _Size = Annotated[
    tuple[int, int],
    describe_field("Image width and height in pixels."),
]
type _XScale[T] = Annotated[T, describe_field("Scale for data on the x axis.")]
type _YScale[T] = Annotated[T, describe_field("Scale for data on the y axis.")]
type _Curves[T] = Annotated[list[T], describe_field("Curves in series index order.")]
type _Complexity = Annotated[
    int,
    describe_field("Complexity constraint or measured value for this record."),
]
type _Provenance = Annotated[
    str,
    describe_field("Expression digest or constraints on its allowed hash buckets."),
]
type _Geometry = Annotated[
    str,
    describe_field("Fingerprint of observed positions and path connections."),
]
type _Quality[T] = Annotated[
    T | None,
    describe_field("Selected image quality tier. None if no tier was selected."),
]
type _Rejections = Annotated[
    tuple[tuple[str, int], ...],
    describe_field("Counts grouped by reason a sampling candidate was rejected."),
]
type _DrawTrace = Annotated[
    tuple[tuple[str, str], ...],
    describe_field("Resolved selectors recorded for the sample."),
]
type _Sampling = Annotated[
    str,
    describe_field("Mode used to select the observation positions."),
]
type _X = Annotated[Points, describe_field("Observation positions in data units.")]
type _Amplitude = Annotated[
    float,
    describe_field("Scale applied to the normalized expression value."),
]
type _Offset = Annotated[float, describe_field("Vertical shift in data units.")]
type _Observed = Annotated[
    np.ndarray[tuple[int], np.dtype[np.bool_]],
    describe_field("Boolean flags for measurements that remain after dropout."),
]
type _Breaks = Annotated[
    np.ndarray[tuple[int], np.dtype[np.bool_]],
    describe_field("Intervals across which the path must remain disconnected."),
]
type _Gap = Annotated[
    tuple[float, float] | None,
    describe_field("Optional missing interval on the normalized x axis."),
]
type _Uncertainty = Annotated[
    float,
    describe_field("Lower uncertainty size in data units."),
]
type _Errorbar = Annotated[
    bool,
    describe_field("Draw uncertainty bars for this curve."),
]
type _Band = Annotated[bool, describe_field("Draw an uncertainty band for this curve.")]
type _Domain = Annotated[
    tuple[float, float],
    describe_field("Data x bounds used to normalize the observations."),
]
type _Noise = Annotated[
    Points | None,
    describe_field("Y noise in data units for each observation. None if absent."),
]
type _UncertaintyUpper = Annotated[
    float | None,
    describe_field("Upper uncertainty size when different from the lower size."),
]
type LatentExpression[T] = Annotated[
    T,
    describe_field("Expression tree that defines the curve before observation noise."),
]
type ExpressionName = Annotated[str, describe_field("Leaf family or operator.")]
type ExpressionParameters = Annotated[
    tuple[float, ...],
    describe_field("Values in the leaf family's parameter order."),
]
type ExpressionChildren[T] = Annotated[
    tuple[T, ...],
    describe_field("Operator operands in evaluation order."),
]
type _Attempt = Annotated[int, describe_field("Retry number for a reserved sample.")]
type Evaluator = Callable[[Points, tuple[float, ...], list[Points] | None], Points]
type Derivative = Callable[[Points, tuple[float, ...]], Points]
