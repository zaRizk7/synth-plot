"""Compare masks for the metrics, the split audit, and the mask fields."""

import numpy as np

from ..sample.types import Array


def mask_iou(left: Array, right: Array) -> float:
    """Return intersection over union for two Boolean masks.

    Returns:
        The intersection divided by the union, or 1 for an empty union.

    Raises:
        ValueError: The masks have different shapes.
    """
    if left.shape != right.shape:
        raise ValueError("Masks must have the same shape")
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left & right) / union) if union else 1.0
