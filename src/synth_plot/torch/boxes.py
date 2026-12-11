"""Convert boxes between layouts and box deltas in PyTorch.

`xyxy` is left, top, right, bottom. `xywh` is left, top, width, height.
`cxcywh` is centre x, centre y, width, height. `dxdydwdh` encodes a box
against a reference box. The centre offset is measured in reference widths
and heights, and the size is the log of the ratio to the reference size.
"""

from typing import Literal, get_args

import torch

type BoxCoding = Literal["xyxy", "xywh", "cxcywh", "dxdydwdh"]
_CODINGS: tuple[BoxCoding, ...] = get_args(BoxCoding.__value__)


def _to_xyxy(boxes: torch.Tensor, kind: str) -> torch.Tensor:
    """Return boxes in a layout as two corners."""
    if kind == "xyxy":
        return boxes
    start, extent = boxes[..., :2], boxes[..., 2:]
    low = start if kind == "xywh" else start - extent / 2
    return torch.cat((low, low + extent), dim=-1)


def _from_xyxy(boxes: torch.Tensor, kind: str) -> torch.Tensor:
    """Return corner boxes in a layout."""
    if kind == "xyxy":
        return boxes
    low, high = boxes[..., :2], boxes[..., 2:]
    start = low if kind == "xywh" else (low + high) / 2
    return torch.cat((start, high - low), dim=-1)


def _layout(boxes: torch.Tensor, source: str, target: str) -> torch.Tensor:
    """Convert boxes between two layouts, keeping a stored width and height.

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

    With the box `g` and the reference `p` as centre and size, the deltas are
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
        ValueError: A format is unknown, both formats are deltas, or the
            reference is missing, given without deltas, or has a width or
            height that is not positive.
    """
    for kind in (source, target):
        if kind not in _CODINGS:
            raise ValueError(
                f"Unknown box format {kind!r}. Use one of {', '.join(_CODINGS)}"
            )
    deltas = (source == "dxdydwdh", target == "dxdydwdh")
    if all(deltas):
        raise ValueError("dxdydwdh cannot be on both sides")
    if not any(deltas):
        if reference is not None:
            raise ValueError("Only dxdydwdh takes a reference")
        return _layout(boxes, source, target)
    if reference is None:
        raise ValueError("dxdydwdh needs a reference")
    other = target if deltas[0] else source
    centre = _layout(reference, other, "cxcywh")
    if not bool((centre[..., 2:] > 0).all()):
        raise ValueError("The reference needs a positive width and height")
    if deltas[1]:
        box = _layout(boxes, source, "cxcywh")
        offset = (box[..., :2] - centre[..., :2]) / centre[..., 2:]
        size = torch.log(box[..., 2:] / centre[..., 2:])
        return torch.cat((offset, size), dim=-1)
    start = boxes[..., :2] * centre[..., 2:] + centre[..., :2]
    extent = torch.exp(boxes[..., 2:]) * centre[..., 2:]
    return _layout(torch.cat((start, extent), dim=-1), "cxcywh", target)
