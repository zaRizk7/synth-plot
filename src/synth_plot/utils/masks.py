"""Compare masks for the metrics, the split audit, and the mask fields."""

import numpy as np

from ..sample.types import Array as ImageArray
from .types import Array, ArrayNamespace, aligned_arrays, array_of


def mask_iou(left: ImageArray, right: ImageArray) -> float:
    """Return intersection over union for two Boolean masks.

    Returns:
        The intersection divided by the union, or 1 for an empty union.

    Raises:
        ValueError: The masks have different shapes.
    """
    if left.shape != right.shape:
        raise ValueError("Masks must have the same shape")
    return iou_from_counts(
        int(np.count_nonzero(left & right)), int(np.count_nonzero(left | right))
    )


def iou_from_counts(intersection: int, union: int) -> float:
    """Divide an intersection count by a union count.

    Returns:
        The intersection divided by the union, or 1 for an empty union.
    """
    return intersection / union if union else 1.0


def mask_area(mask: object) -> int:
    """Count the foreground of a Boolean mask.

    Returns:
        The foreground cell count.
    """
    xp, values = array_of(mask)
    return int(xp.count_nonzero(values))


def boolean_support(values: Array, support: object) -> Array:
    """Check that a support array is Boolean and on the input device.

    Returns:
        The original support array.

    Raises:
        TypeError: The support is not a Boolean array of the input namespace
            and device.
    """
    xp, _, valid = aligned_arrays(values, support)
    if not xp.isdtype(valid.dtype, "bool"):
        raise TypeError("Validity must be Boolean")
    return valid


def instance_support(
    xp: ArrayNamespace,
    valid: Array,
    shape: tuple[int, ...],
    axis: tuple[int, ...],
) -> Array:
    """Reduce compact spatial support before broadcasting to the term layout.

    Returns:
        Eligibility flags, with the spatial axes removed.
    """
    return xp.broadcast_to(xp.any(valid, axis=axis), shape)


def equals_label(xp: ArrayNamespace, array: Array, label: int) -> Array:
    """Compare label IDs without narrowing out-of-range IDs.

    Returns:
        A Boolean grid with one flag per cell.
    """
    if xp.isdtype(array.dtype, "bool"):
        in_range = label in (0, 1)
    else:
        limits = xp.iinfo(array.dtype)
        in_range = limits.min <= label <= limits.max
    return xp.equal(array, label) if in_range else xp.zeros_like(array, dtype=xp.bool)
