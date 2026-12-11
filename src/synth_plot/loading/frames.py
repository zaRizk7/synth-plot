"""Convert record coordinates between output pixels and the loader's frames."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from msgspec import Struct

from ..sample.coordinates import Coordinates, plot_origin_extent
from ..sample.types import Array, Box, Points
from .definition import (
    BoxOptions,
    CoordinateOptions,
    PlotBoxOptions,
    check_coordinates,
)
from .geometry import Transform
from .types import (
    BoxFormat,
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
    corners = _encode(_corners(boxes), options, context)
    return _layout(_ordered(corners), options.format)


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
    corners = _corners(_corner_layout(values, options.format))
    return _ordered(_decode(corners, options, context))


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
    values = np.asarray(boxes, dtype=np.float64)
    return values.reshape(*values.shape[:-1], 2, 2)


def _ordered(corners: Points) -> Array:
    """Join corner points into boxes with the smaller value first on each axis.

    Args:
        corners: `(..., 2, 2)` first and second corner as x, y, in any frame.

    Returns:
        `(..., 4)` boxes as x0, y0, x1, y1 with x0 <= x1 and y0 <= y1.
    """
    return np.concatenate((corners.min(axis=-2), corners.max(axis=-2)), axis=-1)


def _layout(boxes: Array, kind: BoxFormat) -> Array:
    """Lay out ordered corner boxes in a box format.

    Args:
        boxes: `(..., 4)` boxes as x0, y0, x1, y1 with the smaller value first
            on each axis.
        kind: `xyxy` for corners, `xywh` for the lower-valued corner and the
            size, or `cxcywh` for the center and the size.

    Returns:
        The boxes as corners, corner and size, or center and size.
    """
    if kind == "xyxy":
        return boxes
    low, high = boxes[..., :2], boxes[..., 2:]
    start = low if kind == "xywh" else (low + high) / 2
    return np.concatenate((start, high - low), axis=-1)


def _corner_layout(values: Array, kind: BoxFormat) -> Array:
    """Return boxes in a box format as two corners.

    Args:
        values: `(..., 4)` boxes laid out as `kind`.
        kind: Layout of `values`: `xyxy`, `xywh`, or `cxcywh`.

    Returns:
        The boxes as x0, y0, x1, y1.
    """
    values = np.asarray(values, dtype=np.float64)
    if kind == "xyxy":
        return values
    start, extent = values[..., :2], values[..., 2:]
    low = start if kind == "xywh" else start - extent / 2
    return np.concatenate((low, low + extent), axis=-1)
