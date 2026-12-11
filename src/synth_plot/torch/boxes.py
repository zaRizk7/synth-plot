"""Convert boxes between layouts and box deltas in PyTorch.

`xyxy` is the lower corner then the upper corner: lower x, lower y, upper x,
upper y. `xywh` is the lower corner plus sizes: lower x, lower y, width,
height. The lower corner is the top left in the image frames, where y grows
downward, and the bottom left in `plot_area` and `centered`, where y points
up. `cxcywh` is center x, center y, width, height. `dxdydwdh` encodes a box
against a reference box. The center offset is measured in reference widths
and heights, and the size is the log of the ratio to the reference size.
"""

from typing import get_args

import torch

from ..loading.types import BoxFormat
from .types import BoxCoding

_CODINGS: tuple[BoxCoding, ...] = (*get_args(BoxFormat.__value__), "dxdydwdh")


def _to_xyxy(boxes: torch.Tensor, kind: BoxFormat) -> torch.Tensor:
    """Return boxes in a layout as two corners.

    Args:
        boxes: `(..., 4)` boxes in the layout `kind`.
        kind: Layout of `boxes`: `xyxy`, `xywh`, or `cxcywh`.

    Returns:
        `(..., 4)` boxes as x0, y0, x1, y1. The first corner is the lower one
        on each axis when the width and height are positive.
    """
    if kind == "xyxy":
        return boxes
    start, extent = boxes[..., :2], boxes[..., 2:]
    low = start if kind == "xywh" else start - extent / 2
    return torch.cat((low, low + extent), dim=-1)


def _from_xyxy(boxes: torch.Tensor, kind: BoxFormat) -> torch.Tensor:
    """Return corner boxes in a layout.

    Args:
        boxes: `(..., 4)` boxes as x0, y0, x1, y1.
        kind: Layout of the result: `xyxy`, `xywh`, or `cxcywh`.

    Returns:
        `(..., 4)` boxes in the layout `kind`. A corner and size layout gives
        x, y, width, height, and a center and size layout gives center x,
        center y, width, height.
    """
    if kind == "xyxy":
        return boxes
    low, high = boxes[..., :2], boxes[..., 2:]
    start = low if kind == "xywh" else (low + high) / 2
    return torch.cat((start, high - low), dim=-1)


def _layout(boxes: torch.Tensor, source: BoxFormat, target: BoxFormat) -> torch.Tensor:
    """Convert boxes between two layouts, keeping a stored width and height.

    Args:
        boxes: `(..., 4)` boxes in the source layout.
        source: Layout of `boxes`: `xyxy`, `xywh`, or `cxcywh`.
        target: Layout of the result, from the same three.

    Returns:
        The boxes in the target layout. Equal layouts return the input, and
        `xywh` and `cxcywh` move the start by half the size.
    """
    if source == target:
        return boxes
    if {source, target} == {"xywh", "cxcywh"}:
        start, extent = boxes[..., :2], boxes[..., 2:]
        half = extent / 2 if target == "cxcywh" else -extent / 2
        return torch.cat((start + half, extent), dim=-1)
    return _from_xyxy(_to_xyxy(boxes, source), target)


def convert_boxes(
    boxes: torch.Tensor,
    source: BoxCoding,
    target: BoxCoding,
    *,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert boxes between layouts, or to and from deltas of a reference box.

    With the box `g` and the reference `p` as center and size, the deltas are
    `dx = (gx - px) / pw`, `dy = (gy - py) / ph`, `dw = log(gw / pw)`, and
    `dh = log(gh / ph)`. The conversion works on the last axis, keeps the
    dtype and device, and is differentiable. Equal formats return `boxes`
    itself. Layouts that store a width and height keep them as they are, so
    a narrow box survives half precision.

    Args:
        boxes: `(..., 4)` boxes in the source format.
        source: Format of `boxes`.
        target: Format of the result.
        reference: `(..., 4)` reference boxes in the other side's format,
            broadcast against `boxes`. Give it exactly when one side is
            `dxdydwdh`.

    Returns:
        The boxes in the target format, in the shape of the broadcast boxes.

    Raises:
        ValueError: A format is unknown, naming `source` or `target`, both
            formats are deltas, or the
            reference is missing, given without deltas, or has a width or
            height that is not positive.
    """
    for argument, kind in (("source", source), ("target", target)):
        if kind not in _CODINGS:
            raise ValueError(
                f"Unknown box format {kind!r} for {argument}. "
                f"Use one of {', '.join(_CODINGS)}"
            )
    if source != "dxdydwdh" and target != "dxdydwdh":
        if reference is not None:
            raise ValueError("Only dxdydwdh takes a reference")
        return _layout(boxes, source, target)
    if source != "dxdydwdh":
        centre = _reference(reference, source)
        box = _layout(boxes, source, "cxcywh")
        offset = (box[..., :2] - centre[..., :2]) / centre[..., 2:]
        size = torch.log(box[..., 2:] / centre[..., 2:])
        return torch.cat((offset, size), dim=-1)
    if target != "dxdydwdh":
        centre = _reference(reference, target)
        start = boxes[..., :2] * centre[..., 2:] + centre[..., :2]
        extent = torch.exp(boxes[..., 2:]) * centre[..., 2:]
        return _layout(torch.cat((start, extent), dim=-1), "cxcywh", target)
    raise ValueError("dxdydwdh cannot be on both sides")


def _reference(reference: torch.Tensor | None, kind: BoxFormat) -> torch.Tensor:
    """Return the reference boxes of a delta encoding as center and size.

    Args:
        reference: Reference boxes, or None when none was given.
        kind: Layout of the reference boxes.

    Returns:
        The reference boxes in `cxcywh`.

    Raises:
        ValueError: The reference is missing or has a width or height that is
            not positive.
    """
    if reference is None:
        raise ValueError("dxdydwdh needs a reference")
    centre = _layout(reference, kind, "cxcywh")
    if not bool((centre[..., 2:] > 0).all()):
        raise ValueError("The reference needs a positive width and height")
    return centre
