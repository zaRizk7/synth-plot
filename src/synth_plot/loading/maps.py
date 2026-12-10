"""Derive dense ink fields at an output stride.

Use `ink_maps` to turn per-series coverage into the requested ink fields on a
`ceil(H / stride) × ceil(W / stride)` grid, and `ink_supervision` to mark the
cells those fields may be trained on.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from typing import Literal

import numpy as np

from ..fields.masks import segmentation
from ..sample.records import Sample
from ..sample.types import Array
from .definition import SERIES_MAPS

_FLOAT_FIELDS = frozenset({"coverage", "visible_coverage", "occluded_coverage", "soft"})


def downsample(values: Array, stride: int, *, reduce: Literal["mean", "any"]) -> Array:
    """Reduce the last two axes in blocks of `stride × stride` pixels.

    The axes are zero-padded to a multiple of `stride`. `mean` divides each block
    sum by the number of pixels that lie inside the image, so edge blocks are not
    darkened by the padding. `any` is a logical OR over the block.

    Args:
        values: Array with the image rows and columns on its last two axes.
        stride: Block side in pixels.
        reduce: Block reduction, `mean` or `any`.

    Returns:
        Array with the last two axes of size `ceil(H / stride)` and
        `ceil(W / stride)`.
    """
    if stride == 1:
        return values.astype(bool) if reduce == "any" else values
    height, width = values.shape[-2:]
    rows, cols = math.ceil(height / stride), math.ceil(width / stride)
    pad = [(0, 0)] * (values.ndim - 2) + [
        (0, rows * stride - height),
        (0, cols * stride - width),
    ]
    blocks = np.pad(values, pad).reshape(*values.shape[:-2], rows, stride, cols, stride)
    if reduce == "any":
        return blocks.astype(bool).any(axis=(-3, -1))
    dtype = values.dtype if values.dtype.kind == "f" else np.float32
    present = np.outer(_extent(height, stride), _extent(width, stride)).astype(dtype)
    mean: Array = blocks.sum(axis=(-3, -1), dtype=dtype) / present
    return mean


def _extent(size: int, stride: int) -> Array:
    """Return the in-image pixels along one axis for each block."""
    count = math.ceil(size / stride)
    extent = np.full(count, stride, dtype=np.int64)
    extent[-1] = size - stride * (count - 1)
    return extent


def draw_order(sample: Sample, count: int) -> tuple[int, ...]:
    """Return the zero-based series paint order of a chart.

    Args:
        sample: Chart whose metadata may carry a one-based `draw_order`.
        count: Number of series, used when the chart stores no order.

    Returns:
        Series indices from the first painted to the last.
    """
    stored = sample.metadata.get("draw_order")
    if isinstance(stored, list):
        return tuple(int(str(value)) - 1 for value in stored)
    return tuple(range(count))


def ink_maps(
    coverage: Array,
    visible: Array,
    names: Collection[str],
    *,
    stride: int,
    threshold: float,
    order: tuple[int, ...],
) -> dict[str, Array]:
    """Build the requested ink fields at an output stride.

    Float fields come from the block-averaged coverage. Bool and label fields use
    coverage with values at or below `threshold` zeroed first, so a block holds
    ink when any of its pixels exceeds the threshold.

    Args:
        coverage: Per-series coverage of shape `(S, H, W)`.
        visible: Per-series visible coverage of shape `(S, H, W)`.
        names: Ink field names to build.
        stride: Output stride in pixels.
        threshold: Coverage at or below this value is not ink.
        order: Zero-based series paint order.

    Returns:
        The requested fields keyed by name, each of grid size
        `ceil(H / stride) × ceil(W / stride)`.
    """
    requested = set(names)
    maps: dict[str, Array] = {}
    soft = requested & _FLOAT_FIELDS
    if soft:
        maps.update(
            segmentation(
                downsample(coverage, stride, reduce="mean"),
                downsample(visible, stride, reduce="mean"),
                soft,
                order,
            )
        )
    hard = requested - _FLOAT_FIELDS
    if hard:
        inked = [
            np.where(array > threshold, array, 0).astype(array.dtype)
            for array in (coverage, visible)
        ]
        maps.update(
            segmentation(
                downsample(inked[0], stride, reduce="mean"),
                downsample(inked[1], stride, reduce="mean"),
                hard,
                order,
            )
        )
    return maps


def ink_supervision(
    name: str, array: Array, valid: Array, present: Array, *, stride: int
) -> Array:
    """Mark where an ink field is supervised.

    A grid cell is supervised when any pixel of its block is valid. Per-series
    fields are further limited to the slots that hold a series.

    Args:
        name: Ink field name.
        array: The field at its output stride.
        valid: Valid pixels of the output image, shape `(H, W)`.
        present: Slots that hold a series, one flag for each slot of `array`.
        stride: Output stride of `array` in pixels.

    Returns:
        Boolean mask with the shape of `array`.

    Raises:
        ValueError: `array` is not the stride grid of `valid`, or `present`
            does not have one flag for each series slot.
    """
    grid = downsample(valid, stride, reduce="any")
    if grid.shape != array.shape[-2:]:
        rows, cols = array.shape[-2:]
        raise ValueError(
            f"{name} at stride {stride} needs a {grid.shape[0]} x {grid.shape[1]} "
            f"grid, not {rows} x {cols}"
        )
    if name not in SERIES_MAPS:
        return grid
    if present.shape != array.shape[:1]:
        raise ValueError(
            f"{name} has {array.shape[0]} series slots, "
            f"but present has {present.shape[0]} flags"
        )
    return present[:, None, None] & grid
