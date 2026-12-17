"""Score aligned image points from axis projections."""

from collections.abc import Mapping
from typing import Unpack

from ..utils.geometry import point_distances
from ..utils.statistics import Contribution, with_metric_reductions
from ..utils.types import BatchReductionOptions, aligned_arrays, floating_dtype
from .dense import error_contributions, mean_absolute_error
from .matching import ErrorCount


@with_metric_reductions(mean_absolute_error.reducer)
def axis_projection_error(
    y_true: object,
    y_pred: object,
    **reductions: Unpack[BatchReductionOptions],
) -> Mapping[int, Contribution[ErrorCount] | None]:
    """Measure how far apart two projections place the same data points.

    Args:
        y_true: Ground-truth image points of shape (N, 2) in (x, y) order.
        y_pred: Predicted image points for the same N observations.
        **reductions: Standard batch reduction options.

    Returns:
        Mean distance in pixels, or None for empty input or nonfinite distances.

    Raises:
        ValueError: The projections do not have the same (N, 2) shape.
    """
    xp, left, right = aligned_arrays(y_true, y_pred)
    if left.shape != right.shape or left.shape[1:] != (2,):
        raise ValueError("Axis projections must have the same (N, 2) shape")
    dtype = floating_dtype(xp, left, right)
    distances = point_distances(xp, xp.astype(left, dtype), xp.astype(right, dtype))
    if not bool(xp.all(xp.isfinite(distances))):
        return {1: None}
    return error_contributions(xp, distances, None, None)
