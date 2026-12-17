"""Measure the distance between matched landmarks."""

import numpy as np

from ..sample.types import ImagePoint


def landmark_distance(y_true: ImagePoint, y_pred: ImagePoint) -> float:
    """Measure the Euclidean distance between two landmarks.

    Args:
        y_true: Ground-truth location in (x, y) order on the image.
        y_pred: Predicted location on the same image grid.

    Returns:
        The distance in pixels.
    """
    return float(np.linalg.norm(np.subtract(y_true, y_pred)))
