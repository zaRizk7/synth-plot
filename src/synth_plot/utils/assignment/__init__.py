"""Select one-to-one pairs from a matrix of scores."""

from typing import Any

import numpy as np
from array_api_compat import array_namespace
from numpy.typing import NDArray

from ..types import Array, ArrayNamespace
from .types import Match as Match


def assign_pairs(
    scores: NDArray[Any],
    eligible: NDArray[np.bool_] | None = None,
    *,
    optimal: bool = False,
) -> list[Match]:
    """Choose one-to-one pairs with greedy or exact assignment.

    Args:
        scores: Matrix of real or Boolean scores. Larger values are better.
        eligible: Boolean mask of allowed pairs. None allows all pairs.
        optimal: Use exact assignment with SciPy when true. Use greedy
            assignment by default.

    Returns:
        Zero-based row and column indices with their original scores.

    Raises:
        TypeError: Greedy assignment received scores that are neither real
            numbers nor Boolean.
        ValueError: The inputs are misaligned or eligible scores are non-finite.
        ImportError: Exact assignment was requested without SciPy.
    """
    assign = assign_exact if optimal else assign_greedy
    return assign(scores, eligible)


def assign_greedy(scores: object, eligible: object | None = None) -> list[Match]:
    """Choose disjoint pairs in descending score, row, and column order.

    Args:
        scores: Matrix of real or Boolean scores. Larger values are better.
        eligible: Boolean mask of allowed pairs in the same array namespace.
            None allows all pairs.

    Returns:
        Zero-based row and column indices with their original scores.

    Raises:
        TypeError: The inputs use different namespaces or scores are neither
            real numbers nor Boolean.
        ValueError: The inputs are misaligned or eligible scores are non-finite.
    """
    if not isinstance(scores, Array) or (
        eligible is not None and not isinstance(eligible, Array)
    ):
        raise TypeError("Expected arrays from one Array API namespace")
    xp: ArrayNamespace = array_namespace(scores, eligible)
    values, allowed = scores, eligible
    if not xp.isdtype(values.dtype, ("real floating", "integral", "bool")):
        raise TypeError("Expected real or Boolean assignment scores")
    if len(values.shape) != 2 or (
        allowed is not None
        and (allowed.shape != values.shape or not xp.isdtype(allowed.dtype, "bool"))
    ):
        raise ValueError(
            "Assignment requires a score matrix and an aligned Boolean eligibility matrix"
        )
    if allowed is None:
        allowed = xp.ones_like(values, dtype=xp.bool)
    weights = values[allowed]
    if not bool(xp.all(xp.isfinite(weights))):
        raise ValueError("Eligible assignment scores must be finite")
    row_indices, col_indices = xp.nonzero(allowed)
    ranked = sorted(
        (
            (float(weights[i]), int(row_indices[i]), int(col_indices[i]))
            for i in range(weights.shape[0])
        ),
        reverse=True,
    )
    matches = []
    rows_used: set[int] = set()
    columns_used: set[int] = set()
    for value, row, column in ranked:
        if row not in rows_used and column not in columns_used:
            matches.append((row, column, value))
            rows_used.add(row)
            columns_used.add(column)
    return matches


def assign_exact(
    scores: NDArray[Any], eligible: NDArray[np.bool_] | None = None
) -> list[Match]:
    """Maximize the pair count, then the total score, with exact assignment.

    The Hungarian algorithm is a classical solver for this assignment problem.
    This function uses SciPy's modified Jonker–Volgenant algorithm.

    Args:
        scores: Matrix of scores. Larger values are better.
        eligible: Boolean mask of allowed pairs. None allows all pairs.

    Returns:
        Zero-based row and column indices with their original scores.

    Raises:
        ValueError: The inputs are misaligned or eligible scores are non-finite.
        ImportError: SciPy is unavailable.
    """
    allowed, weights = _exact_inputs(scores, eligible)
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:
        raise ImportError("Install synth-plot[metrics] for exact matching") from exc

    count_rows, count_cols = scores.shape
    row, col = linear_sum_assignment(allowed, maximize=True)
    cardinality = int(np.count_nonzero(allowed[row, col]))
    if not cardinality:
        return []

    size = count_rows + count_cols - cardinality
    costs = np.full((size, size), np.inf)
    costs[:count_rows, :count_cols][allowed] = -weights
    costs[:count_rows, count_cols:] = 0.0
    costs[count_rows:, :count_cols] = 0.0
    rows, columns = linear_sum_assignment(costs)
    return [
        (int(i), int(j), float(scores[i, j]))
        for i, j in zip(rows, columns, strict=True)
        if i < count_rows and j < count_cols
    ]


def _exact_inputs(
    scores: NDArray[Any], eligible: NDArray[np.bool_] | None
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Validate NumPy score and eligibility arrays for exact assignment.

    Args:
        scores: Matrix of scores.
        eligible: Boolean mask of allowed pairs. None allows all pairs.

    Returns:
        The eligibility mask and its scores in row order.

    Raises:
        ValueError: The inputs are misaligned or eligible scores are non-finite.
    """
    if scores.ndim != 2 or (
        eligible is not None
        and (eligible.shape != scores.shape or eligible.dtype != np.bool_)
    ):
        raise ValueError(
            "Assignment requires a score matrix and an aligned Boolean eligibility matrix"
        )
    allowed = np.ones(scores.shape, dtype=bool) if eligible is None else eligible
    weights = scores[allowed].astype(np.float64)
    if not np.isfinite(weights).all():
        raise ValueError("Eligible assignment scores must be finite")
    return allowed, weights
