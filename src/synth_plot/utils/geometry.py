"""Measure point and segment distances on the input device in bounded blocks."""

from collections.abc import Callable
from typing import Concatenate

from .types import Array, ArrayNamespace, aligned_arrays, floating_dtype

_BLOCK = 128


def projection_fraction[A](off_x: A, off_y: A, vx: A, vy: A) -> A:
    """Project onto a segment given offsets from the query to its start.

    Returns:
        Fractions in [0, 1]. A point segment has fraction zero.

    Raises:
        TypeError: The namespace changes the array type.
    """
    xp, x, y = aligned_arrays(off_x, off_y)
    _, dx, dy = aligned_arrays(vx, vy)
    length2 = dx**2 + dy**2
    divisor = xp.where(xp.equal(length2, 0), 1, length2)
    fraction = xp.clip(-(x * dx + y * dy) / divisor, 0, 1)
    if not isinstance(fraction, type(off_x)):
        raise TypeError("Projection fractions must keep the input array type")
    return fraction


def validate_order(p: float) -> None:
    """Check the order of an Lp norm, including the maximum norm.

    Raises:
        ValueError: The order is less than one or is not a number.
    """
    if not p >= 1:
        raise ValueError("p must be at least one, or positive infinity")


def point_distances(
    xp: ArrayNamespace, left: Array, right: Array, *, p: float = 2
) -> Array:
    """Measure aligned or broadcast floating-point vectors along the last axis.

    Returns:
        One Lp distance per pair, for p >= 1 including positive infinity.
    """
    validate_order(p)
    return xp.linalg.vector_norm(right - left, axis=-1, ord=p)


def pairwise_distances(left: object, right: object, *, p: float = 2) -> Array:
    """Compare rows of two point sets with the Lp norm.

    Returns:
        The rectangular distance matrix for one block of points.
    """
    xp, a, b = aligned_arrays(left, right)
    if xp.isdtype(a.dtype, "integral") or xp.isdtype(b.dtype, "integral"):
        dtype = floating_dtype(xp, a, b)
        a, b = xp.astype(a, dtype), xp.astype(b, dtype)
    return point_distances(xp, a[:, None, :], b[None, :, :], p=p)


def segment_distances(query: Array, target: Array) -> Array:
    """Measure Euclidean distances from points to the nearest segment positions.

    Args:
        query: Points with x and y in the first two entries of the last axis.
        target: Segments as (x, y, dx, dy) along the last axis. The other axes
            broadcast with the query axes.

    Returns:
        One distance per pair of point and segment.
    """
    xp, points, segments = aligned_arrays(query, target)
    x, y = segments[..., 0] - points[..., 0], segments[..., 1] - points[..., 1]
    dx, dy = segments[..., 2], segments[..., 3]
    fraction = projection_fraction(x, y, dx, dy)
    residual = xp.stack((x + fraction * dx, y + fraction * dy), axis=-1)
    return xp.linalg.vector_norm(residual, axis=-1, ord=2)


def _block_scores[A: Array](
    metric: Callable[[A, A], object], left: A, right: A
) -> Array:
    """Check one block of pair scores.

    Returns:
        Floating or Boolean scores, with the first operand on rows.

    Raises:
        ValueError: The callback does not return one score per pair.
    """
    xp, _, scores = aligned_arrays(left, metric(left, right))
    if scores.shape != (left.shape[0], right.shape[0]):
        raise ValueError("Expected a pairwise score matrix with one score per pair")
    if xp.isdtype(scores.dtype, "integral"):
        return xp.astype(scores, xp.float32)
    return scores


def nearest_scores[A: Array](
    left: A,
    right: A,
    pairwise: Callable[[A, A], object],
    *,
    maximize: bool = False,
    reverse_pairwise: Callable[[A, A], object] | None = None,
) -> tuple[Array, Array] | None:
    """Reduce bounded blocks to a nearest score for each element on both sides.

    Both callbacks take the same inputs in the same order. The optional second
    callback measures the reverse direction, still with left elements on rows.

    Returns:
        Row and column extrema, or None if either collection is empty.
    """
    xp, _, _ = aligned_arrays(left, right)
    if not left.shape[0] or not right.shape[0]:
        return None
    reduce = xp.max if maximize else xp.min
    rows: list[Array] = []
    columns: list[Array] = []
    for i in range(0, left.shape[0], _BLOCK):
        x = left[i : i + _BLOCK]
        row: list[Array] = []
        column: list[Array] = []
        for j in range(0, right.shape[0], _BLOCK):
            y = right[j : j + _BLOCK]
            scores = _block_scores(pairwise, x, y)
            row.append(reduce(scores, axis=1))
            if reverse_pairwise is not None:
                scores = _block_scores(reverse_pairwise, x, y)
            column.append(reduce(scores, axis=0))
        rows.append(reduce(xp.stack(row, axis=0), axis=0))
        columns.append(xp.concat(column, axis=0))
    return xp.concat(rows, axis=0), reduce(xp.stack(columns, axis=0), axis=0)


def directed_mean(scores: tuple[Array, Array]) -> Array:
    """Combine the two directions with equal weight.

    Returns:
        An array scalar on the original device.
    """
    first, second = scores
    xp, _, _ = aligned_arrays(first, second)
    return (xp.mean(first) + xp.mean(second)) / 2


def chamfer[A, **P](
    pairwise_metric: Callable[Concatenate[A, A, P], object],
    *,
    maximize: bool = False,
    reverse_pairwise: Callable[Concatenate[A, A, P], object] | None = None,
) -> Callable[Concatenate[A, A, P], Array | None]:
    """Bind a pairwise cost or similarity to a symmetric nearest-score mean.

    Each callback receives left and right blocks and all caller options. Return
    one row per left item and one column per right item, even for the reverse
    direction. Set maximize for similarities. Ties retain the same score.

    Returns:
        A function that gives each directed mean half the weight. It returns
        None for an empty collection and an array scalar otherwise.
    """

    def score(left: A, right: A, /, *args: P.args, **kwargs: P.kwargs) -> Array | None:
        if not isinstance(left, Array) or not isinstance(right, Array):
            raise TypeError("Expected arrays from one Array API namespace")
        nearest = nearest_scores(
            left,
            right,
            lambda x, y: pairwise_metric(x, y, *args, **kwargs),
            maximize=maximize,
            reverse_pairwise=None
            if reverse_pairwise is None
            else lambda x, y: reverse_pairwise(x, y, *args, **kwargs),
        )
        return None if nearest is None else directed_mean(nearest)

    return score
