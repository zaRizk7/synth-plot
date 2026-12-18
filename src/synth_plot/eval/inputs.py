"""Bind loader outputs and map prediction records to source pixel edges."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

from msgspec import Struct
from msgspec import field as struct_field
from msgspec.structs import replace

from ..loading.definition import (
    SERIES_MAPS,
    BoxOptions,
    CoordinateOptions,
    KeypointOptions,
    Loading,
    MapOptions,
    PlotBoxOptions,
    PointOptions,
    option_of,
)
from ..loading.frames import FrameContext, boxes_to_source, points_to_source
from ..loading.geometry import Transform
from ..sample.records import Sample
from ..utils.grids import gather_nearest, pixel_center_cells
from ..utils.types import Array, aligned_arrays, array_of
from ..views.transforms import Warp
from . import types
from .settings import metrics_settings

if TYPE_CHECKING:
    from ..torch.batch import Batch
    from ..torch.types import BatchField

_OUTPUT = CoordinateOptions("pixels", "unit", "edges")
SOURCE_OPTIONS = CoordinateOptions("source_pixels", "unit", "edges")


class DensePrediction[A](Struct, frozen=True):
    """A dense field on a declared native grid."""

    values: types._DenseValues[A]
    canvas: types._DenseCanvas
    present: types._DensePresent[A] = True
    stride: types._DenseStride = 1
    threshold: types._DenseThreshold = struct_field(
        default_factory=lambda: metrics_settings().reference_threshold
    )
    layout: types._DenseLayout = None


class CurvePrediction[A](Struct, frozen=True):
    """Predicted curve paths in series slot order."""

    points: types._CurvePoints[A]
    options: types._PredictionOptions = _OUTPUT
    valid: types._PredictionValid[A] = None
    links: types._CurveLinks[A] = None
    scores: types._PredictionScores[A] = None
    present: types._CurvePresent[A] = None


class KeypointPrediction[A](Struct, frozen=True):
    """Keypoints with optional kinds and parent series."""

    keypoints: types._KeypointValues[A]
    options: types._PredictionOptions = _OUTPUT
    valid: types._PredictionValid[A] = None
    series: types._PredictionSeries[A] = None
    kind: types._PredictionKind[A] = None
    visible: types._PredictionVisible[A] = None
    scores: types._PredictionScores[A] = None


class BoxPrediction[A](Struct, frozen=True):
    """Chart element boxes in one frame and layout."""

    boxes: types._BoxValues[A]
    options: types._PredictionOptions = _OUTPUT
    format: types._PredictionFormat = "xyxy"
    reference: types._BoxReference[A] = None
    labels: types._PredictionLabels[A] = None
    valid: types._PredictionValid[A] = None
    series: types._PredictionSeries[A] = None
    scores: types._PredictionScores[A] = None
    in_frame: types._PredictionInFrame[A] = None


class ChartPrediction[A](Struct, frozen=True):
    """A chart's predictions in their declared frames and grids."""

    source: types._PredictionSource
    dense: types._PredictionDense[DensePrediction[A]] = {}
    curves: types._PredictionRecord[CurvePrediction[A]] = None
    keypoints: types._PredictionRecord[KeypointPrediction[A]] = None
    boxes: types._PredictionRecord[BoxPrediction[A]] = None
    plot_box: types._PredictionRecord[BoxPrediction[A]] = None
    transform: types._PredictionTransform = None
    canvas: types._PredictionCanvas = None
    legend_oracle: types._OracleSeries[A] = None


class SourceChartPrediction[A](Struct, frozen=True):
    """A chart's geometry in source pixels and its dense fields on native grids."""

    source: types._PredictionSource
    context: types._PredictionContext
    dense: types._PredictionDense[DensePrediction[A]]
    curves: types._PredictionRecord[CurvePrediction[A]]
    keypoints: types._PredictionRecord[KeypointPrediction[A]]
    boxes: types._PredictionRecord[BoxPrediction[A]]
    plot_box: types._PredictionRecord[BoxPrediction[A]]


def to_source[A](
    truth: Sample,
    prediction: ChartPrediction[A],
    *,
    context: FrameContext | None = None,
) -> SourceChartPrediction[A]:
    """Check chart identity and move the prediction geometry to source pixels.

    Args:
        truth: The source chart, before the loader places it.
        prediction: The arrays and their declared frames. All arrays use a
            common namespace and device.
        context: Optional placement and coordinate frame. If omitted, use
            the prediction's placement and canvas to place the truth frame.

    Returns:
        Predictions in source pixel edges with boxes in `xyxy` order.
        Invalid slots keep their original values. Dense fields keep their
        native values, canvas, and stride for losses. Use `dense_to_source`
        with a dense level and the returned context to score it on the source grid.

    Raises:
        ValueError: The chart ID, placement, canvas, or a record is invalid.
    """
    if truth.metadata.get("sample_id") != prediction.source.sample_id:
        raise ValueError("Prediction sample_id does not match the source chart")
    height, width = truth.image.shape[:2]
    size = (width, height)
    if context is None:
        transform = prediction.transform or Transform(
            Warp((1.0, 1.0), (0.0, 0.0), size), size
        )
        coordinates = transform.warp.coordinates(truth.coordinates)
        context = FrameContext(
            transform, coordinates.plot_bounds, coordinates, prediction.canvas
        )
    if context.transform.source != size:
        raise ValueError("The placement source size must match the source chart")
    if prediction.transform is not None and prediction.transform != context.transform:
        raise ValueError("Prediction placement does not match the frame context")
    if prediction.canvas is not None and prediction.canvas != context.canvas:
        raise ValueError("Prediction canvas does not match the frame context")

    _check_chart_arrays(prediction, context)
    curves = prediction.curves
    if curves is not None:
        curves = _source_curves(curves, context)
    keypoints = prediction.keypoints
    if keypoints is not None:
        keypoints = _source_keypoints(keypoints, context)
    return SourceChartPrediction(
        prediction.source,
        context,
        prediction.dense,
        curves,
        keypoints,
        _source_boxes(prediction.boxes, context),
        _source_boxes(prediction.plot_box, context),
    )


def dense_to_source[A](
    prediction: DensePrediction[A], context: FrameContext, source_shape: tuple[int, int]
) -> A:
    """Sample a dense prediction at the centers of the source pixels.

    Args:
        prediction: One native dense level on the placed or padded canvas.
        context: The original source-to-output placement and optional padded canvas.
        source_shape: Height and width of the original source raster, in pixels.

    Returns:
        Values on the source pixel grid with their original axis order, dtype,
        device, and value units. Source pixels outside the placed image receive
        zero. For a hard mask, apply the threshold to the native values first
        and project the resulting Boolean mask. Read the native presence flags
        to select fields or series slots for scoring.

    Raises:
        ValueError: The source shape or the dense grid declaration is invalid.
    """
    height, width = source_shape
    if (width, height) != context.transform.source:
        raise ValueError("The source shape must match the placement source size")
    row_axis = check_dense(prediction.stride, prediction, context)
    warp = context.transform.warp
    cols, x_valid = pixel_center_cells(
        width, warp.size[0], warp.scale[0], warp.offset[0], prediction.stride
    )
    rows, y_valid = pixel_center_cells(
        height, warp.size[1], warp.scale[1], warp.offset[1], prediction.stride
    )
    return gather_nearest(
        prediction.values, rows, cols, y_valid[:, None] & x_valid, row_axis=row_axis
    )


def _check_chart_arrays[A](
    prediction: ChartPrediction[A], context: FrameContext
) -> None:
    """Check the common namespace and device and the dense grid metadata."""
    arrays: list[A] = []
    if prediction.legend_oracle is not None:
        arrays.append(prediction.legend_oracle)
    if prediction.curves is not None:
        arrays.append(prediction.curves.points)
    if prediction.keypoints is not None:
        arrays.append(prediction.keypoints.keypoints)
    for boxes in (prediction.boxes, prediction.plot_box):
        if boxes is not None:
            arrays.append(boxes.boxes)
    for field in prediction.dense.values():
        levels = field.items() if isinstance(field, dict) else ((field.stride, field),)
        for stride, level in levels:
            check_dense(stride, level, context)
            arrays.append(level.values)
    for array in arrays[1:]:
        aligned_arrays(arrays[0], array)


def check_dense[A](
    stride: int, level: DensePrediction[A], context: FrameContext
) -> int:
    """Check a dense level's grid declaration and optional presence mask.

    Returns:
        The position of the row axis of the values.

    Raises:
        TypeError: The values or presence flags have an unsupported dtype.
        ValueError: The grid declaration or the presence shape is invalid.
    """
    if type(level.stride) is not int or level.stride < 1 or stride != level.stride:
        raise ValueError("Dense stride must be positive and match its level key")
    if len(level.canvas) != 2 or any(
        type(size) is not int or size < 1 for size in level.canvas
    ):
        raise ValueError("Dense canvas dimensions must be positive integers")
    placed = context.transform.warp.size
    if any(size < needed for size, needed in zip(level.canvas, placed, strict=True)):
        raise ValueError("The dense canvas must cover the placed image")
    if context.canvas is not None and level.canvas not in (placed, context.canvas):
        raise ValueError(
            "The dense canvas must match the placed image or padded canvas"
        )
    if not math.isfinite(level.threshold):
        raise ValueError("Dense threshold must be finite")
    xp, array = array_of(level.values)
    if not xp.isdtype(array.dtype, ("bool", "integral", "real floating")):
        raise TypeError("Dense values must be Boolean or real-valued")
    slots = False
    if not isinstance(level.present, bool):
        _, _, flag = aligned_arrays(level.values, level.present)
        if not xp.isdtype(flag.dtype, "bool"):
            raise TypeError("Dense presence must be Boolean")
        slots = flag.shape != ()
        if slots and (len(array.shape) < 3 or flag.shape != array.shape[:1]):
            raise ValueError("Dense presence must be scalar or match the leading slots")
    width, height = level.canvas
    grid = ((height + stride - 1) // stride, (width + stride - 1) // stride)
    return _dense_row_axis(array.shape, grid, level.layout, slots=slots)


def _dense_row_axis(
    shape: tuple[int, ...],
    grid: tuple[int, int],
    layout: types.DenseLayout | None,
    *,
    slots: bool,
) -> int:
    """Resolve spatial axes for the declared grid and optional series flags.

    Returns:
        Zero for spatial-first arrays, or the position of the next-to-last axis.

    Raises:
        ValueError: The layout is unknown or does not place the grid.
    """
    if layout not in (None, "spatial_first", "spatial_last"):
        raise ValueError("Dense layout must be spatial_first or spatial_last")
    if slots and layout == "spatial_first":
        raise ValueError("Dense series flags need a spatial_last layout")
    if layout != "spatial_last" and not slots and shape[:2] == grid:
        return 0
    if layout != "spatial_first" and shape[-2:] == grid:
        return len(shape) - 2
    raise ValueError(
        f"Dense shape {shape} does not place grid {grid} on its spatial axes"
    )


def _metadata(
    values: object, name: str, array: object | None, shape: tuple[int, ...], dtype: str
) -> Array | None:
    """Check the shape, dtype, namespace, and device of optional metadata.

    Returns:
        The checked array, or None for absent metadata.

    Raises:
        TypeError: The metadata has another dtype, namespace, or device.
        ValueError: The metadata has another shape.
    """
    if array is None:
        return None
    xp, _, field = aligned_arrays(values, array)
    if field.shape != shape:
        raise ValueError(f"{name} needs shape {shape}, got {field.shape}")
    if not xp.isdtype(field.dtype, dtype):
        raise TypeError(f"{name} must use a {dtype} dtype")
    return field


def intersect_valid[A](first: A | None, second: A | None) -> A | None:
    """Use both supplied eligibility masks without changing their device.

    Returns:
        The intersection of the masks, or the only supplied mask.

    Raises:
        TypeError: A mask is not an array.
    """
    if first is None:
        return second
    if second is None:
        return first
    if not isinstance(first, Array) or not isinstance(second, Array):
        raise TypeError("Expected arrays from one Array API namespace")
    return first & second


def check_curves(
    curves: CurvePrediction[object],
) -> tuple[Array, Array | None, Array | None, Array | None]:
    """Check the point, flag, and link arrays of a curve record.

    Returns:
        The (S, P, 2) points and the valid, present, and link flags.

    Raises:
        TypeError: A companion array has another dtype or device.
        ValueError: An array has the wrong shape.
    """
    xp, points = array_of(curves.points)
    if len(points.shape) != 3 or points.shape[-1] != 2:
        raise ValueError("Curve points need shape (S, P, 2)")
    slots, count = points.shape[:2]
    valid = _metadata(points, "curve valid", curves.valid, (slots, count), "bool")
    present = _metadata(points, "curve present", curves.present, (slots,), "bool")
    links = None
    if curves.links is not None:
        _, _, links = aligned_arrays(points, curves.links)
        if links.shape not in ((slots, max(count - 1, 0)), (slots, 0)):
            raise ValueError(
                "Curve links need one flag per adjacent pair or an empty link axis"
            )
        if not xp.isdtype(links.dtype, "bool"):
            raise TypeError("Curve links must be Boolean")
    return points, valid, present, links


def _source_curves[A](
    curves: CurvePrediction[A], context: FrameContext
) -> CurvePrediction[A]:
    """Map curve geometry and keep the series and per-point metadata.

    Returns:
        The curve record in source pixels.

    Raises:
        TypeError: A companion array has another dtype or device.
        ValueError: An array has the wrong shape or a point is invalid.
    """
    points, valid, present, _ = check_curves(curves)
    slots = points.shape[0]
    _metadata(points, "curve scores", curves.scores, (slots,), "real floating")
    if present is not None:
        xp, _ = array_of(points)
        covered = (
            xp.ones_like(points[..., 0], dtype=xp.bool) if valid is None else valid
        )
        valid = covered & present[:, None]
    mapped = points_to_source(curves.points, curves.options, context, valid=valid)
    return replace(curves, points=mapped, options=SOURCE_OPTIONS)


def check_keypoints(record: KeypointPrediction[object]) -> Array:
    """Check the point and companion arrays of a keypoint record.

    Returns:
        The (K, 2) points.

    Raises:
        TypeError: A companion array has another dtype or device.
        ValueError: An array has the wrong shape.
    """
    _, points = array_of(record.keypoints)
    if len(points.shape) != 2 or points.shape[-1] != 2:
        raise ValueError("Keypoints need shape (K, 2)")
    shape = points.shape[:-1]
    _metadata(points, "keypoint kind", record.kind, shape, "integral")
    _metadata(points, "keypoint series", record.series, shape, "integral")
    _metadata(points, "keypoint valid", record.valid, shape, "bool")
    _metadata(points, "keypoint visible", record.visible, shape, "bool")
    return points


def _source_keypoints[A](
    keypoints: KeypointPrediction[A], context: FrameContext
) -> KeypointPrediction[A]:
    """Map keypoint coordinates and keep their kinds, slots, and visibility.

    Returns:
        The keypoint record in source pixels.

    Raises:
        TypeError: A companion array has another dtype or device.
        ValueError: An array has the wrong shape or a point is invalid.
    """
    points = check_keypoints(keypoints)
    shape = points.shape[:-1]
    _metadata(points, "keypoint scores", keypoints.scores, shape, "real floating")
    valid = keypoints.valid
    if keypoints.options.frame == "data":
        valid = intersect_valid(valid, keypoints.visible)
    mapped = points_to_source(
        keypoints.keypoints, keypoints.options, context, valid=valid
    )
    return replace(keypoints, keypoints=mapped, options=SOURCE_OPTIONS)


def check_boxes(record: BoxPrediction[object]) -> Array:
    """Check the box and companion arrays of a box record.

    Returns:
        The (B, 4) or (4,) boxes.

    Raises:
        TypeError: A companion array has another dtype or device.
        ValueError: An array has the wrong shape.
    """
    _, boxes = array_of(record.boxes)
    if len(boxes.shape) not in (1, 2) or boxes.shape[-1] != 4:
        raise ValueError("Boxes need shape (B, 4) or (4,)")
    shape = boxes.shape[:-1]
    _metadata(boxes, "box labels", record.labels, shape, "integral")
    _metadata(boxes, "box series", record.series, shape, "integral")
    _metadata(boxes, "box valid", record.valid, shape, "bool")
    _metadata(boxes, "box in_frame", record.in_frame, shape, "bool")
    return boxes


def _source_boxes[A](
    record: BoxPrediction[A] | None, context: FrameContext
) -> BoxPrediction[A] | None:
    """Map boxes and keep their classes, slots, and support.

    Returns:
        Boxes in source pixels in `xyxy` order, or None for an absent field.

    Raises:
        TypeError: A companion array has another dtype or device.
        ValueError: An array has the wrong shape or a box is invalid.
    """
    if record is None:
        return None
    boxes = check_boxes(record)
    _metadata(boxes, "box scores", record.scores, boxes.shape[:-1], "real floating")
    mapped = boxes_to_source(
        record.boxes,
        record.options,
        context,
        format=record.format,
        reference=record.reference,
        valid=intersect_valid(record.valid, record.in_frame),
    )
    return replace(
        record, boxes=mapped, options=SOURCE_OPTIONS, format="xyxy", reference=None
    )


def map_predictions[A](
    definition: Loading,
    batch: Batch,
    predictions: types.BatchedPredictions[A],
    *,
    threshold: float | None = None,
) -> tuple[ChartPrediction[A], ...]:
    """Bind aligned batched outputs to the targets loaded by a batch.

    Args:
        definition: The definition used to build the batch.
        batch: The loader batch, including chart identities and placements.
        predictions: Arrays by target name, with a leading chart axis and
            the loaded target shapes. Use a stride mapping for a multi-level
            dense target. Omit fields or stride levels when unavailable.
        threshold: Inclusive dense mask threshold. None uses the packaged default.

    Returns:
        One chart record per batch row, with views of the caller's arrays.
        Aligned record fields use the loader's flags and slot metadata.
        Direct chart records can declare independent detection slots.

    Raises:
        KeyError: A prediction is not a target that the batch loads.
        ValueError: Another loader definition prepared the batch.
    """
    if batch.definition_fingerprint != definition.fingerprint():
        raise ValueError("Batch belongs to a different loader definition")
    names = definition.split_fields(batch.split)
    for name in predictions:
        if name not in names or name not in batch.fields or name == "coordinates":
            raise KeyError(
                f"{name!r} is not a prediction target loaded by {batch.split!r}"
            )
    height, width = batch.image.shape[-2:]
    canvas = (width, height)
    records = [
        ChartPrediction[A](source, transform=transform, canvas=canvas)
        for source, transform in zip(batch.source, batch.transform, strict=True)
    ]
    for name in names:
        if name in predictions:
            records = _bind_target(
                definition,
                batch,
                records,
                name,
                predictions[name],
                canvas=canvas,
                threshold=threshold,
            )
    return tuple(records)


def _aligned(name: str, values: object, target: object) -> None:
    """Match a caller array to the shape and device of its loaded target.

    Raises:
        TypeError: The values are not an array on the target device.
        ValueError: The values have another shape.
    """
    _, array, expected = aligned_arrays(values, target)
    if array.shape != expected.shape:
        raise ValueError(f"{name} needs shape {expected.shape}, got {array.shape}")


def _bind_target[A](
    definition: Loading,
    batch: Batch,
    records: list[ChartPrediction[A]],
    name: str,
    values: A | Mapping[int, A],
    *,
    canvas: tuple[int, int],
    threshold: float | None,
) -> list[ChartPrediction[A]]:
    """Bind one column of predictions in batch order.

    Returns:
        New chart records that carry the bound target, in batch order.

    Raises:
        TypeError: A record target receives a stride mapping.
    """
    target = batch.fields[name]
    option = definition.options[name]
    if isinstance(option, MapOptions):
        return _bind_dense(
            batch, records, name, values, option, canvas=canvas, threshold=threshold
        )
    if isinstance(values, Mapping):
        raise TypeError(f"{name} needs one array, not a stride mapping")
    bound: list[ChartPrediction[A]] = []
    if isinstance(target, types.PointTarget):
        _aligned(name, values, target.points)
        points_options = option_of(definition.options, name, PointOptions)
        slots = batch.fields["series_present"]
        for index, record in enumerate(records):
            points = _row(values, index)
            curves = CurvePrediction(
                points,
                points_options,
                valid=_loaded(target.valid, index, points),
                links=_loaded(target.links, index, points),
                present=_loaded(slots, index, points),
            )
            bound.append(replace(record, curves=curves))
    elif isinstance(target, types.KeypointTarget):
        _aligned(name, values, target.keypoints)
        key_options = option_of(definition.options, name, KeypointOptions)
        for index, record in enumerate(records):
            keys = _row(values, index)
            keypoints = KeypointPrediction(
                keys,
                key_options,
                valid=_loaded(target.present, index, keys),
                series=_loaded(target.series, index, keys),
                kind=_loaded(target.kind, index, keys),
                visible=_loaded(target.visible, index, keys),
            )
            bound.append(replace(record, keypoints=keypoints))
    elif isinstance(target, types.BoxTarget):
        _aligned(name, values, target.boxes)
        box_options = option_of(definition.options, name, BoxOptions)
        for index, record in enumerate(records):
            boxes = _row(values, index)
            prediction = BoxPrediction(
                boxes,
                box_options,
                box_options.format,
                labels=_loaded(target.labels, index, boxes),
                valid=_loaded(target.present, index, boxes),
                series=_loaded(target.series, index, boxes),
                in_frame=_loaded(target.in_frame, index, boxes),
            )
            bound.append(replace(record, boxes=prediction))
    else:
        _aligned(name, values, target)
        plot_options = option_of(definition.options, name, PlotBoxOptions)
        for index, record in enumerate(records):
            plot_box = BoxPrediction(
                _row(values, index), plot_options, plot_options.format
            )
            bound.append(replace(record, plot_box=plot_box))
    return bound


def _bind_dense[A](
    batch: Batch,
    records: list[ChartPrediction[A]],
    name: str,
    values: A | Mapping[int, A],
    options: MapOptions,
    *,
    canvas: tuple[int, int],
    threshold: float | None,
) -> list[ChartPrediction[A]]:
    """Bind native grids to the loader strides and the padded canvas.

    Returns:
        New chart records that carry the bound grids, in batch order.
    """
    target = batch.fields[name]
    arrays = _dense_arrays(name, target, values, options.levels[0])
    if not arrays:
        return records
    if threshold is None:
        threshold = metrics_settings().reference_threshold
    per_series = name in SERIES_MAPS
    bound: list[ChartPrediction[A]] = []
    for index, record in enumerate(records):
        dense = {}
        for stride, array in arrays.items():
            grid = _row(array, index)
            present: bool | A = True
            if per_series:
                present = _loaded(batch.fields["series_present"], index, grid)
            dense[stride] = DensePrediction(
                grid,
                canvas,
                present,
                stride=stride,
                threshold=threshold,
                layout="spatial_last" if per_series else "spatial_first",
            )
        field = dense if isinstance(target, dict) else dense[options.levels[0]]
        bound.append(replace(record, dense={**record.dense, name: field}))
    return bound


def _dense_arrays[A](
    name: str, target: BatchField, values: A | Mapping[int, A], first_stride: int
) -> dict[int, A]:
    """Match caller grids to the loaded grids of a single or multi-level target.

    Returns:
        The caller arrays by stride, in the loader's stride order.

    Raises:
        TypeError: The values do not match the single or multi-level target.
        ValueError: A prediction stride is not a loaded stride.
    """
    if isinstance(target, dict):
        if not isinstance(values, Mapping):
            raise TypeError(f"{name} needs a mapping from stride to array")
        levels, arrays = target, dict(values)
    elif isinstance(target, types.FieldTarget) and not isinstance(values, Mapping):
        levels, arrays = {first_stride: target}, {first_stride: values}
    else:
        raise TypeError(f"{name} needs one array at stride {first_stride}")
    if any(type(stride) is not int or stride not in levels for stride in arrays):
        raise ValueError(f"{name} prediction stride must be in {tuple(levels)}")
    loaded = [stride for stride in levels if stride in arrays]
    for stride in loaded:
        _aligned(f"{name} at stride {stride}", arrays[stride], levels[stride].target)
    return {stride: arrays[stride] for stride in loaded}


def _row[A](values: A, row: int) -> A:
    """Select a chart slice from an array that has passed alignment checks.

    Returns:
        A view of the row with its original dtype, device, and gradients.

    Raises:
        TypeError: The values are not an array.
    """
    if not isinstance(values, Array):
        raise TypeError("Expected arrays from one Array API namespace")
    return values[row]


def same_type[A](value: object, like: A) -> A:
    """Narrow a computed array to the array type of another array.

    Returns:
        The same array, typed as `like`.

    Raises:
        TypeError: The value is not of that array type.
    """
    if not isinstance(value, type(like)):
        raise TypeError("Arrays must share one array type")
    return value


def _loaded[A](values: object, row: int, like: A) -> A:
    """Select a chart slice of a loader array that pairs with a prediction row.

    Returns:
        A view of the loader row, typed as the prediction array.
    """
    _, array = array_of(values)
    return same_type(array[row], like)
