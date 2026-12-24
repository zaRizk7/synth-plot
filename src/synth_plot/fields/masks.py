"""Derive image-grid masks from ordered artist coverage.

Use segmentation to assemble image-grid targets from coverage arrays in series
index order, and paint_order to read a chart's stored order.
"""

from collections.abc import Mapping
from contextlib import suppress

import numpy as np

from ..sample.types import JSON, Array

VISIBLE_FIELDS = frozenset(
    (
        "binary",
        "semantic",
        "instance",
        "panoptic",
        "soft",
        "visible_multilabel",
        "visible_coverage",
    )
)


def _zero_based(value: JSON) -> int:
    """Convert one stored one-based series index to a zero-based index.

    Args:
        value: Stored index, which is an int, a float with an integral value,
            or a string of a base-10 integer.

    Returns:
        The zero-based series index.

    Raises:
        ValueError: The value is a bool, a non-integral float, or any other type.
    """
    if isinstance(value, str):
        with suppress(ValueError):
            return int(value) - 1
    elif isinstance(value, int | float) and not isinstance(value, bool):
        if isinstance(value, int) or value.is_integer():
            return int(value) - 1
    raise ValueError(f"draw_order entry {value!r} is not an integer")


def paint_order(metadata: Mapping[str, JSON]) -> tuple[int, ...] | None:
    """Read the series paint order that a chart stores.

    Args:
        metadata: Chart metadata, which may carry a one-based `draw_order`.

    Returns:
        Zero-based series indices from the first painted to the last, or None
        when the chart stores no order.

    Raises:
        ValueError: An order entry is a bool, a non-integral float, a string
            that is not a base-10 integer, or any other type.
    """
    stored = metadata.get("draw_order")
    if not isinstance(stored, list):
        return None
    return tuple(_zero_based(value) for value in stored)


def _label_maps(
    visible: Array, requested: set[str], order: tuple[int, ...] | None
) -> dict[str, Array]:
    """Composite the foremost visible series and encode its pixel labels.

    Returns:
        The requested binary, semantic, instance, and panoptic maps.
    """
    maps: dict[str, Array] = {}
    instance = np.zeros(visible.shape[1:], dtype=np.uint16)
    for index in range(len(visible)) if order is None else order:
        instance[visible[index] > 0] = index + 1
    binary = instance > 0
    if "binary" in requested:
        maps["binary"] = binary
    if "semantic" in requested:
        maps["semantic"] = binary.astype(np.uint8)
    if "instance" in requested:
        maps["instance"] = instance
    if "panoptic" in requested:
        maps["panoptic"] = np.where(binary, instance.astype(np.uint32) + (1 << 16), 0)
    return maps


def segmentation(
    coverage: np.ndarray,
    visible: np.ndarray | None,
    requested: set[str],
    order: tuple[int, ...] | None = None,
) -> dict[str, Array]:
    """Combine per-series coverage into the requested segmentation maps.

    Args:
        coverage: Per-series pixel coverage.
        visible: Per-series visibility or coverage used for compositing.
        requested: Names of the requested output fields.
        order: Series indices in paint order.

    Returns:
        Requested segmentation rasters keyed by field name.
    """
    maps: dict[str, Array] = {}
    if "coverage" in requested:
        maps["coverage"] = coverage
    maps.update(
        (name, coverage > 0) for name in ("amodal", "multilabel") if name in requested
    )
    if "ambiguous" in requested:
        maps["ambiguous"] = np.count_nonzero(coverage, axis=0) > 1
    if visible is None:
        return maps
    if "visible_coverage" in requested:
        maps["visible_coverage"] = visible
    if "occluded_coverage" in requested:
        maps["occluded_coverage"] = np.maximum(coverage - visible, 0)
    if "soft" in requested:
        maps["soft"] = visible.sum(axis=0)
    if "visible_multilabel" in requested:
        maps["visible_multilabel"] = visible > 0
    if requested.intersection(("binary", "semantic", "instance", "panoptic")):
        maps.update(_label_maps(visible, requested, order))
    return maps


def mask_iou(left: Array, right: Array) -> float:
    """Return intersection over union for two Boolean masks.

    Args:
        left: First input to the comparison.
        right: Second input to the comparison.

    Returns:
        Intersection over union for two Boolean masks.

    Raises:
        ValueError: The masks have different shapes.
    """
    if left.shape != right.shape:
        raise ValueError("Masks must have the same shape")
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left & right) / union) if union else 1.0
