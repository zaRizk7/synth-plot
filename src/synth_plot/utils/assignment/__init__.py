"""Select one-to-one pairs from a matrix of scores."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .types import Match as Match


def assign_pairs(
    scores: NDArray[Any],
    eligible: NDArray[np.bool_] | None = None,
    *,
    optimal: bool = False,
) -> list[Match]:
    """Choose one-to-one pairs with greedy or exact assignment.

    Args:
        scores: Matrix of scores. Larger values are better.
        eligible: Boolean mask of allowed pairs. None allows all pairs.
        optimal: Use exact assignment with SciPy when true. Use greedy
            assignment by default.

    Returns:
        Zero-based row and column indices with their original scores.

    Raises:
        ValueError: The inputs are misaligned or eligible scores are non-finite.
        ImportError: Exact assignment was requested without SciPy.
    """
    assign = assign_exact if optimal else assign_greedy
    return assign(scores, eligible)


def assign_greedy(
    scores: NDArray[Any], eligible: NDArray[np.bool_] | None = None
) -> list[Match]:
    """Choose disjoint pairs in descending score, row, and column order.

    Args:
        scores: Matrix of scores. Larger values are better.
        eligible: Boolean mask of allowed pairs. None allows all pairs.

    Returns:
        Zero-based row and column indices with their original scores.

    Raises:
        ValueError: The inputs are misaligned or eligible scores are non-finite.
    """
    allowed, weights = _assignment_inputs(scores, eligible)
    ranked = sorted(
        (
            (float(weight), int(row), int(col))
            for (row, col), weight in zip(np.argwhere(allowed), weights, strict=True)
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
    allowed, weights = _assignment_inputs(scores, eligible)
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:
        raise ImportError("Install synth-plot[science] for exact matching") from exc

    count_rows, count_cols = scores.shape
    row, col = linear_sum_assignment(allowed, maximize=True)
    cardinality = int(np.count_nonzero(allowed[row, col]))
    if not cardinality:
        return []

    # Dummy rows and columns fix the pair count without changing real scores.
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


def _assignment_inputs(
    scores: NDArray[Any], eligible: NDArray[np.bool_] | None
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Validate score and eligibility arrays for either assignment method.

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
