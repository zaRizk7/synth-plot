"""Convert boxes between layouts and reference deltas in their array namespace.

`xyxy` is the lower corner then the upper corner: lower x, lower y, upper x,
upper y. `xywh` is the lower corner plus sizes: lower x, lower y, width,
height. The lower corner is the top left in the image frames, where y grows
downward, and the bottom left in `plot_area` and `centered`, where y points
up. `cxcywh` is center x, center y, width, height. `dxdydwdh` encodes a box
against a reference box. The center offset is measured in reference widths
and heights, and the size is the log of the ratio to the reference size.
"""

from typing import get_args

from array_api_compat import array_namespace

from .types import Array, ArrayNamespace, BoxCoding, BoxFormat

_CODINGS: tuple[BoxCoding, ...] = (*get_args(BoxFormat.__value__), "dxdydwdh")


def convert_boxes[A](
    boxes: A, source: BoxCoding, target: BoxCoding, *, reference: A | None = None
) -> A:
    """Convert `(..., 4)` boxes between layouts in the input namespace.

    Equal layouts return the input. Conversions between layouts that store a
    size keep a narrow box intact in float16.

    Args:
        boxes: Real-valued boxes in the source layout.
        source: Layout of `boxes`.
        target: Layout of the result.
        reference: Real-valued boxes in the layout of the side that
            is not a delta. The leading axes broadcast against `boxes`.

    Returns:
        Boxes in the target layout, with the broadcast shape. Operations
        keep the device and follow the namespace's promotion rules for mixed
        dtypes. PyTorch gradients stay connected.

    Raises:
        TypeError: An input is not a real-valued array, or the arrays
            have different namespaces.
        ValueError: A layout or box shape is invalid, or the reference is
            missing, unexpected, or has a width or height that is not positive.
    """
    for argument, kind in (("source", source), ("target", target)):
        if kind not in _CODINGS:
            raise ValueError(
                f"Unknown box format {kind!r} for {argument}. "
                f"Use one of {', '.join(_CODINGS)}"
            )
    if source != "dxdydwdh" and target != "dxdydwdh" and reference is not None:
        raise ValueError("Only dxdydwdh takes a reference")
    if not isinstance(boxes, Array) or (
        reference is not None and not isinstance(reference, Array)
    ):
        raise TypeError("Expected arrays from one Array API namespace")
    xp: ArrayNamespace = array_namespace(boxes, reference)
    _check_boxes(xp, boxes)
    if source == "dxdydwdh":
        if target == "dxdydwdh":
            raise ValueError("dxdydwdh cannot be on both sides")
        center = _reference(xp, reference, target)
        start = boxes[..., :2] * center[..., 2:] + center[..., :2]
        extent = xp.exp(boxes[..., 2:]) * center[..., 2:]
        decoded = xp.concat((start, extent), axis=-1)
        return _layout(xp, decoded, "cxcywh", target)
    if target == "dxdydwdh":
        center = _reference(xp, reference, source)
        box = _layout(xp, boxes, source, "cxcywh")
        offset = (box[..., :2] - center[..., :2]) / center[..., 2:]
        size = xp.log(box[..., 2:] / center[..., 2:])
        return xp.concat((offset, size), axis=-1)
    return _layout(xp, boxes, source, target)


def check_xyxy(xp: ArrayNamespace, boxes: Array, valid: Array | None = None) -> None:
    """Require finite `xyxy` boxes with positive area in eligible slots.

    Args:
        xp: Namespace of the arrays.
        boxes: `(..., 4)` real boxes as left, top, right, bottom.
        valid: Boolean flag for each box slot. None checks every slot.

    Raises:
        TypeError: The coordinates are not real-valued.
        ValueError: The last dimension is not 4, or an eligible box is
            nonfinite or has no positive area.
    """
    _check_boxes(xp, boxes)
    usable = xp.all(xp.isfinite(boxes), axis=-1) & xp.all(
        boxes[..., 2:] > boxes[..., :2], axis=-1
    )
    if valid is not None:
        usable = usable | ~valid
    if not bool(xp.all(usable)):
        raise ValueError("Eligible boxes must be finite and have positive area")


def overlaps(
    xp: ArrayNamespace, truth: Array, prediction: Array
) -> tuple[Array, Array]:
    """Compare aligned or broadcast floating `xyxy` boxes.

    Returns:
        Intersection over union and generalized intersection over union. A
        pair without area has zero for both.
    """
    low, high = truth[..., :2], truth[..., 2:]
    other_low, other_high = prediction[..., :2], prediction[..., 2:]
    size, other_size = high - low, other_high - other_low
    shared = xp.clip(xp.minimum(high, other_high) - xp.maximum(low, other_low), 0, None)
    hull = xp.maximum(high, other_high) - xp.minimum(low, other_low)
    intersection = shared[..., 0] * shared[..., 1]
    union = (
        size[..., 0] * size[..., 1]
        + other_size[..., 0] * other_size[..., 1]
        - intersection
    )
    enclosing = hull[..., 0] * hull[..., 1]
    iou = intersection / xp.where(union > 0, union, 1)
    return iou, iou - (enclosing - union) / xp.where(enclosing > 0, enclosing, 1)


def _check_boxes(xp: ArrayNamespace, boxes: Array) -> None:
    """Require four real coordinates along the last dimension.

    Raises:
        TypeError: The coordinates are not real-valued.
        ValueError: The last dimension is not 4.
    """
    if boxes.shape[-1:] != (4,):
        raise ValueError("Boxes need a last dimension of 4")
    if not xp.isdtype(boxes.dtype, ("integral", "real floating")):
        raise TypeError("Expected a real-valued box array")


def _layout[A: Array](
    xp: ArrayNamespace, boxes: A, source: BoxFormat, target: BoxFormat
) -> A:
    """Convert box layouts and preserve sizes between corner-size layouts.

    Returns:
        The boxes in the target layout.
    """
    if source == target:
        return boxes
    start, extent = boxes[..., :2], boxes[..., 2:]
    if source == "xyxy":
        low, high = start, extent
        start = low if target == "xywh" else (low + high) / 2
        extent = high - low
    elif target == "xyxy":
        if source == "cxcywh":
            start = start - extent / 2
        extent = start + extent
    else:
        half = extent / 2 if target == "cxcywh" else -extent / 2
        start = start + half
    return xp.concat((start, extent), axis=-1)


def _reference[A: Array](xp: ArrayNamespace, reference: A | None, kind: BoxFormat) -> A:
    """Return reference boxes as centers and positive sizes.

    Returns:
        Reference boxes in `cxcywh` layout.

    Raises:
        TypeError: The reference coordinates are not real-valued.
        ValueError: The reference is missing, has an invalid shape, or has
            a width or height that is not positive.
    """
    if reference is None:
        raise ValueError("dxdydwdh needs a reference")
    _check_boxes(xp, reference)
    center = _layout(xp, reference, kind, "cxcywh")
    if not bool(xp.all(center[..., 2:] > 0)):
        raise ValueError("The reference needs a positive width and height")
    return center
