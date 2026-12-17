"""Measure distances between paths in image coordinates."""

import numpy as np

from ..sample.types import Points


def curve_distance(y_true: Points, y_pred: Points) -> float:
    """Measure the mean symmetric nearest-point distance between paths.

    Args:
        y_true: Nonempty array of ground-truth points in (x, y) order.
        y_pred: Nonempty array of predicted points in (x, y) order.

    Returns:
        A path distance in image pixels.
    """

    def nearest(source: Points, target: Points) -> float:
        """Average the distance from each source point to its closest target.

        Returns:
            The mean distance in pixels.
        """
        total = 0.0
        for start in range(0, len(source), 128):
            delta = source[start : start + 128, None, :] - target[None, :, :]
            total += float(np.sqrt(np.min(np.sum(delta**2, axis=-1), axis=1)).sum())
        return total / len(source)

    return (nearest(y_true, y_pred) + nearest(y_pred, y_true)) / 2
