"""Map pixel centers to grid cells and gather spatial arrays."""

import numpy as np
from array_api_compat import array_namespace
from numpy.typing import NDArray

from .types import Array, ArrayNamespace


def pixel_center_cells(
    count: int, limit: int, scale: float, offset: float, stride: int
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Map one axis of source pixel centers to output grid cells.

    Args:
        count: Number of pixels on the source axis.
        limit: Extent of the placed image along the output axis in pixels.
        scale: Source-to-output affine scale, which can be negative.
        offset: Source-to-output affine offset in output pixels.
        stride: Number of output pixels per cell.

    Returns:
        Cell indices and a flag for each center inside the placed image.
        Invalid centers use index zero. Float64 geometry fixes cell boundary
        selection before the integer indices move to the prediction device.
    """
    centers = (np.arange(count, dtype=np.float64) + 0.5) * scale + offset
    valid = (centers >= 0) & (centers < limit)
    cells = np.floor(np.where(valid, centers, 0.0) / stride).astype(np.int64)
    return cells, valid


def gather_nearest[A](
    values: A,
    rows: NDArray[np.int64],
    columns: NDArray[np.int64],
    valid: NDArray[np.bool_],
    *,
    row_axis: int,
) -> A:
    """Gather a grid with adjacent spatial axes in its own array namespace.

    Args:
        values: Grid to sample.
        rows: One in-bounds cell index per output row.
        columns: One in-bounds cell index per output column.
        valid: Boolean support in output row and column order.
        row_axis: Nonnegative index of the row axis. The next axis is columns.

    Returns:
        The sampled grid with its original dtype, device, and axis order,
        with zero at unsupported cells.

    Raises:
        TypeError: The values are not an array.
    """
    if not isinstance(values, Array):
        raise TypeError("Expected arrays from one Array API namespace")
    xp: ArrayNamespace = array_namespace(values)
    row_indices = xp.asarray(rows, dtype=xp.int64, device=values.device)
    column_indices = xp.asarray(columns, dtype=xp.int64, device=values.device)
    sampled = xp.take(
        xp.take(values, row_indices, axis=row_axis), column_indices, axis=row_axis + 1
    )
    shape = (1,) * row_axis + valid.shape + (1,) * (len(values.shape) - row_axis - 2)
    mask = xp.asarray(valid, dtype=xp.bool, device=values.device)
    return xp.where(xp.reshape(mask, shape), sampled, xp.zeros_like(sampled))
