"""Convert record coordinates between output pixels and the loader's frames."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from array_api_compat import array_namespace
from msgspec import Struct

from ..sample.coordinates import Coordinates, affine_points, plot_origin_extent
from ..sample.types import Array, Box, Points
from ..utils import boxes as box_layouts
from ..utils.types import Array as NativeArray
from ..utils.types import ArrayNamespace, BoxCoding, aligned_arrays
from .definition import (
    BoxOptions,
    CoordinateOptions,
    PlotBoxOptions,
    check_coordinates,
)
from .geometry import Transform
from .types import (
    FrameName,
    _Canvas,
    _FrameCoordinates,
    _PlotBox,
    _Transform,
)


class FrameContext(Struct, frozen=True):
    """Placement and chart geometry that the coordinate frames refer to."""

    transform: _Transform[Transform]
    plot_box: _PlotBox
    coordinates: _FrameCoordinates[Coordinates]
    canvas: _Canvas = None


def encode_points(
    points: Points, options: CoordinateOptions, context: FrameContext
) -> Points:
    """Convert points from output pixels to a record field's frame.

    Args:
        points: `(..., 2)` x and y in output pixels.
        options: Frame, range, and pixel convention of the field.
        context: Placement and chart geometry of the points.

    Returns:
        The points in the field's frame, in the same shape.

    Raises:
        ValueError: The options do not apply together, the frame needs a
            canvas or plot box that the context lacks, or a normalized frame
            counts pixel centers on an axis of one pixel.
    """
    check_coordinates(options, "options", boxes=False)
    return _encode(points, options, context)


def decode_points(
    values: Points, options: CoordinateOptions, context: FrameContext
) -> Points:
    """Convert points from a record field's frame back to output pixels.

    Args:
        values: `(..., 2)` x and y in the field's frame.
        options: Frame, range, and pixel convention of the field.
        context: Placement and chart geometry of the points.

    Returns:
        The points in output pixels, in the same shape.

    Raises:
        ValueError: The options do not apply together, the frame needs a
            canvas or plot box that the context lacks, or a normalized frame
            counts pixel centers on an axis of one pixel.
    """
    check_coordinates(options, "options", boxes=False)
    return _decode(values, options, context)


def encode_boxes(
    boxes: Array, options: BoxOptions | PlotBoxOptions, context: FrameContext
) -> Array:
    """Convert boxes from output pixels to a record field's frame and layout.

    The corners are converted first, then ordered so that the first corner
    has the smaller value on each axis, then laid out in the field's format.

    Args:
        boxes: `(..., 4)` left, top, right, bottom in output pixels.
        options: Frame, range, pixel convention, and format of the field.
        context: Placement and chart geometry of the boxes.

    Returns:
        The boxes in the field's frame and format, in the same shape.

    Raises:
        ValueError: The options do not apply together, the frame needs a
            canvas or plot box that the context lacks, or a normalized frame
            counts pixel centers on an axis of one pixel.
    """
    check_coordinates(options, "options", boxes=True)
    values = np.asarray(boxes, dtype=np.float64)
    corners = _encode(_corners(values), options, context)
    return box_layouts.convert_boxes(_ordered(corners), "xyxy", options.format)


def decode_boxes(
    values: Array, options: BoxOptions | PlotBoxOptions, context: FrameContext
) -> Array:
    """Convert boxes from a record field's frame and layout to output pixels.

    Args:
        values: `(..., 4)` boxes in the field's frame and format.
        options: Frame, range, pixel convention, and format of the field.
        context: Placement and chart geometry of the boxes.

    Returns:
        `(..., 4)` left, top, right, bottom in output pixels.

    Raises:
        ValueError: The options do not apply together, the frame needs a
            canvas or plot box that the context lacks, or a normalized frame
            counts pixel centers on an axis of one pixel.
    """
    check_coordinates(options, "options", boxes=True)
    boxes = np.asarray(values, dtype=np.float64)
    corners = _corners(box_layouts.convert_boxes(boxes, options.format, "xyxy"))
    return _ordered(_decode(corners, options, context))


def points_to_source[A](
    values: A,
    options: CoordinateOptions,
    context: FrameContext,
    *,
    valid: object | None = None,
) -> A:
    """Convert record points to source pixel edges in the input namespace.

    Args:
        values: Floating-point array of `(..., 2)` x and y in the record frame.
        options: Frame, range, and pixel convention of the record.
        context: Placement and chart geometry of the record.
        valid: Boolean array of valid point slots, or None if all are valid.

    Returns:
        The mapped points in the input shape, dtype, and device. The values of
        invalid slots stay unchanged.

    Raises:
        TypeError: The points or the validity mask are not suitable arrays.
    """
    check_coordinates(options, "options", boxes=False)
    if not isinstance(values, NativeArray):
        raise TypeError("Expected arrays from one Array API namespace")
    xp: ArrayNamespace = array_namespace(values)
    mask = _record_mask(xp, values, valid, 2)
    safe = xp.asarray(0.5, dtype=values.dtype, device=values.device)
    mapped = _points_to_source(xp, xp.where(mask, values, safe), options, context)
    return xp.where(mask, mapped, values)


def points_from_source[A](
    values: A,
    options: CoordinateOptions,
    context: FrameContext,
    *,
    valid: object | None = None,
) -> A:
    """Convert source pixel edges to the frame of a record field.

    Args:
        values: Floating-point array of `(..., 2)` x and y in source pixels.
        options: Frame, range, and pixel convention of the output.
        context: Placement and chart geometry of the record.
        valid: Boolean array of valid point slots, or None if all are valid.

    Returns:
        The mapped points in the input shape, dtype, and device. The values of
        invalid slots stay unchanged.

    Raises:
        TypeError: The points or the validity mask are not suitable arrays.
        ValueError: A valid point has no finite data coordinate.
    """
    check_coordinates(options, "options", boxes=False)
    if not isinstance(values, NativeArray):
        raise TypeError("Expected arrays from one Array API namespace")
    xp: ArrayNamespace = array_namespace(values)
    mask = _record_mask(xp, values, valid, 2)
    if options.frame == "source_pixels" and options.pixel == "edges":
        # A round trip through the placement would add rounding error.
        return values
    warp = context.transform.warp
    output = affine_points(xp, values, warp.scale, warp.offset)
    if options.frame == "data":
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            mapped = context.coordinates.to_data_array(xp, output)
        if not bool(xp.all(xp.isfinite(mapped) | ~mask)):
            raise ValueError("Source points must map to finite data coordinates")
    else:
        scale, offset = _affine(options, context)
        mapped = affine_points(xp, output, scale.tolist(), offset.tolist())
    return xp.where(mask, mapped, values)


def boxes_to_source[A](
    values: A,
    options: CoordinateOptions,
    context: FrameContext,
    *,
    format: BoxCoding,
    reference: A | None = None,
    valid: object | None = None,
) -> A:
    """Convert record boxes to source pixel edges in the input namespace.

    Args:
        values: Floating-point array of `(..., 4)` boxes in the record frame.
        options: Frame, range, and pixel convention of the record.
        context: Placement and chart geometry of the record.
        format: Layout of the boxes.
        reference: Reference boxes in `xyxy` for `dxdydwdh`, or None otherwise.
            The reference uses the input frame, dtype, and device. Its shape
            can broadcast to the shape of `values`.
        valid: Boolean array of valid box slots, or None if all are valid.

    Returns:
        Boxes as left, top, right, bottom in the input shape, dtype, and device.
        The values of invalid slots stay unchanged.

    Raises:
        TypeError: The boxes, reference, or validity mask are not suitable arrays.
        ValueError: An eligible decoded box has nonfinite coordinates or
            nonpositive width or height.
    """
    check_coordinates(options, "options", boxes=True)
    if not isinstance(values, NativeArray):
        raise TypeError("Expected arrays from one Array API namespace")
    xp: ArrayNamespace = array_namespace(values)
    mask = _record_mask(xp, values, valid, 4)
    corners = _record_corners(xp, values, format, reference, mask)
    box_layouts.check_xyxy(xp, corners, mask[..., 0])
    points = xp.reshape(corners, (*values.shape[:-1], 2, 2))
    mapped = _points_to_source(xp, points, options, context)
    first, second = mapped[..., 0, :], mapped[..., 1, :]
    ordered = xp.concat((xp.minimum(first, second), xp.maximum(first, second)), axis=-1)
    return xp.where(mask, ordered, values)


def _record_mask(
    xp: ArrayNamespace, values: NativeArray, valid: object | None, width: int
) -> NativeArray:
    """Check record coordinates and their optional validity mask.

    Returns:
        The mask of valid slots with a trailing broadcast axis.

    Raises:
        TypeError: The coordinates or the mask have the wrong dtype or device.
        ValueError: The coordinates or the mask have the wrong shape.
    """
    if values.shape[-1:] != (width,):
        raise ValueError(f"Record coordinates need a last dimension of {width}")
    if not xp.isdtype(values.dtype, "real floating"):
        raise TypeError("Expected floating-point record coordinates")
    if valid is None:
        return xp.ones_like(values[..., :1], dtype=xp.bool)
    _, _, mask = aligned_arrays(values, valid)
    if not xp.isdtype(mask.dtype, "bool"):
        raise TypeError("The validity mask must be Boolean")
    if mask.shape != values.shape[:-1]:
        raise ValueError("The validity mask must match the shape of record slots")
    return mask[..., None]


def _record_corners(
    xp: ArrayNamespace,
    boxes: NativeArray,
    format: BoxCoding,
    reference: object | None,
    mask: NativeArray,
) -> NativeArray:
    """Decode box layouts and skip unused delta slots and reference boxes.

    Returns:
        Record boxes as corner pairs in the input frame.

    Raises:
        TypeError: The reference has another dtype or device than the boxes.
        ValueError: The reference shape does not broadcast to the box shape.
    """
    zero = xp.asarray(0.0, dtype=boxes.dtype, device=boxes.device)
    boxes = xp.where(mask, boxes, zero)
    if reference is None:
        return box_layouts.convert_boxes(boxes, format, "xyxy")
    _, _, anchor = aligned_arrays(boxes, reference)
    if anchor.dtype != boxes.dtype:
        raise TypeError("Reference boxes must have the coordinate dtype and device")
    if anchor.shape[-1:] != (4,) or (
        np.broadcast_shapes(anchor.shape, boxes.shape) != boxes.shape
    ):
        raise ValueError("Reference boxes must broadcast to the shape of record boxes")
    if format == "dxdydwdh":
        unit = xp.asarray((0, 0, 1, 1), dtype=boxes.dtype, device=boxes.device)
        anchor = xp.where(mask, anchor, unit)
    return box_layouts.convert_boxes(boxes, format, "xyxy", reference=anchor)


def _points_to_source(
    xp: ArrayNamespace,
    values: NativeArray,
    options: CoordinateOptions,
    context: FrameContext,
) -> NativeArray:
    """Apply the frame and placement maps in the record namespace.

    Returns:
        Points in top-left source pixels.

    Raises:
        ValueError: A data coordinate is nonfinite or outside the axis domain.
    """
    if options.frame == "data":
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            output = context.coordinates.to_image_array(xp, values)
        if not bool(xp.all(xp.isfinite(values) & xp.isfinite(output))):
            raise ValueError("Data coordinates must be finite and in the axis domain")
    else:
        scale, offset = _affine(options, context)
        gain = xp.asarray(scale, dtype=values.dtype, device=values.device)
        shift = xp.asarray(offset, dtype=values.dtype, device=values.device)
        output = (values - shift) / gain
    inverse = context.transform.warp.inverse(context.transform.source)
    return affine_points(xp, output, inverse.scale, inverse.offset)


def _encode(
    points: Points, options: CoordinateOptions, context: FrameContext
) -> Points:
    """Convert output pixels to a frame without checking the options.

    Args:
        points: `(..., 2)` x and y in output pixels.
        options: Frame, range, and pixel convention of the field, which the
            caller has already checked.
        context: Placement and chart geometry of the points.

    Returns:
        The points in the frame, in the same shape.
    """
    if options.frame == "data":
        return _rows(context.coordinates.to_data, points)
    scale, offset = _affine(options, context)
    return points * scale + offset


def _decode(
    values: Points, options: CoordinateOptions, context: FrameContext
) -> Points:
    """Convert a frame to output pixels without checking the options.

    Args:
        values: `(..., 2)` x and y in the field's frame.
        options: Frame, range, and pixel convention of the field, which the
            caller has already checked.
        context: Placement and chart geometry of the points.

    Returns:
        The points in output pixels, in the same shape.
    """
    if options.frame == "data":
        return _rows(context.coordinates.to_image, values)
    scale, offset = _affine(options, context)
    return (values - offset) / scale


def _rows(convert: Callable[[Points], Points], points: Points) -> Points:
    """Apply a conversion of `(N, 2)` rows to points of any leading shape.

    Args:
        convert: Function from `(N, 2)` x and y rows to rows in the other
            frame.
        points: `(..., 2)` x and y in the frame that `convert` reads.

    Returns:
        The converted points in the input shape.
    """
    values = np.asarray(points, dtype=np.float64)
    return convert(values.reshape(-1, 2)).reshape(values.shape)


def _affine(options: CoordinateOptions, context: FrameContext) -> tuple[Points, Points]:
    """Return the per-axis map from output pixels to a frame other than data.

    A frame value is `pixels * scale + offset`, with each term as x then y.

    Args:
        options: Frame, range, and pixel convention of the field. `data` has
            no affine map and is not accepted.
        context: Placement and chart geometry. A normalized frame needs the
            plot box or the canvas that its frame counts in.

    Returns:
        The x and y scale and the x and y offset.

    Raises:
        ValueError: The frame needs a plot box or a batch canvas that the
            context lacks, or a normalized frame counts pixel centers on an
            axis of one pixel, which has no span between its first and last
            center.
    """
    frame = options.frame
    if frame in ("plot_area", "centered"):
        scale, offset = _plot_area(context.plot_box)
        if frame == "centered":
            offset = offset - 0.5
    else:
        scale, offset, size = _grid(frame, context)
        centers = options.pixel == "centers"
        if centers:
            offset = offset - 0.5
        if frame in ("image", "canvas"):
            if centers and min(size) < 2:
                axis = "width" if size[0] < 2 else "height"
                raise ValueError(
                    f"the {frame} frame with pixel = 'centers' needs at least 2 "
                    f"pixels on each axis, but its {axis} is {min(size)}"
                )
            count = np.asarray(size, dtype=np.float64) - centers
            scale, offset = scale / count, offset / count
    if options.range == "signed":
        shift = 0.0 if frame == "centered" else 1.0
        scale, offset = 2 * scale, 2 * offset - shift
    return scale, offset


def _grid(
    frame: FrameName, context: FrameContext
) -> tuple[Points, Points, tuple[int, int]]:
    """Map output pixels to the pixel grid that a frame counts in.

    `pixels` counts output pixels, `source_pixels` and `image` count source
    pixels, and `canvas` counts padded batch pixels.

    Args:
        frame: One of `pixels`, `source_pixels`, `image`, or `canvas`.
        context: Placement of the points, and the batch canvas size as width
            and height for the `canvas` frame.

    Returns:
        The x and y scale, the x and y offset, and the grid width and height.

    Raises:
        ValueError: The canvas frame has no batch canvas.
    """
    transform = context.transform
    if frame in ("source_pixels", "image"):
        inverse = transform.warp.inverse(transform.source)
        return np.array(inverse.scale), np.array(inverse.offset), transform.source
    if frame == "canvas":
        if context.canvas is None:
            raise ValueError("The canvas frame needs the padded batch canvas size")
        size = context.canvas
    else:
        size = transform.warp.size
    return np.ones(2), np.zeros(2), size


def _plot_area(plot_box: Box | None) -> tuple[Points, Points]:
    """Map output pixels to the unit plot area with the origin at the bottom left.

    The map is `pixels * scale + offset`, with `1 / width` and `-left / width` on
    x and `-1 / height` and `bottom / height` on y. The width and the `down`
    height come from `plot_origin_extent`, so a degenerate box gives the same
    signed infinities, NaNs, and warnings as the base.

    Args:
        plot_box: Left, top, right, bottom of the plot area in output pixels,
            or None for a chart without one.

    Returns:
        The x and y scale and the x and y offset.

    Raises:
        ValueError: The chart has no plot box.
    """
    if plot_box is None:
        raise ValueError("The plot_area and centered frames need the chart's plot box")
    (left, bottom), (width, height) = plot_origin_extent(plot_box, y_direction="down")
    return np.array([1 / width, -1 / height]), np.array(
        [-left / width, bottom / height]
    )


def _corners(boxes: Array) -> Points:
    """Split `(..., 4)` boxes into `(..., 2, 2)` corner points.

    Args:
        boxes: `(..., 4)` boxes as x0, y0, x1, y1.

    Returns:
        The first and second corner of each box.
    """
    return boxes.reshape(*boxes.shape[:-1], 2, 2)


def _ordered(corners: Points) -> Array:
    """Join corner points into boxes with the smaller value first on each axis.

    Args:
        corners: `(..., 2, 2)` first and second corner as x, y, in any frame.

    Returns:
        `(..., 4)` boxes as x0, y0, x1, y1 with x0 <= x1 and y0 <= y1.
    """
    return np.concatenate((corners.min(axis=-2), corners.max(axis=-2)), axis=-1)
