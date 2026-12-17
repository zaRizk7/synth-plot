"""Score aligned image points from axis projections."""

import numpy as np

from ..sample.types import Points


def axis_projection_error(y_true: Points, y_pred: Points) -> float | None:
    """Measure how far apart two projections place the same data points.

    Args:
        y_true: Ground-truth image points of shape (N, 2) in (x, y) order.
        y_pred: Predicted image points for the same N observations.

    Returns:
        Mean distance in pixels, or None for empty input or nonfinite distances.

    Raises:
        ValueError: The projections do not have the same (N, 2) shape.
    """
    if y_true.shape != y_pred.shape or y_true.shape[1:] != (2,):
        raise ValueError("Axis projections must have the same (N, 2) shape")
    distances = np.linalg.norm(y_true - y_pred, axis=1)
    return (
        float(distances.mean())
        if distances.size and np.isfinite(distances).all()
        else None
    )
