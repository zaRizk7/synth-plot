"""Select one-to-one pairs from a matrix of scores."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

type Match = tuple[int, int, float]


def assign_pairs(
    scores: NDArray[Any],
    eligible: NDArray[np.bool_],
    *,
    optimal: bool = False,
) -> list[Match]:
    """Choose disjoint eligible row and column pairs.

    Args:
        scores: Matrix of scores. Larger values are better.
        eligible: Boolean matrix of allowed pairs.
        optimal: Maximize pair count, then total eligible score, with SciPy.
            The default is greedy in descending score, row, and column order.

    Returns:
        Zero-based row and column indices with their original scores.

    Raises:
        ValueError: The matrices have different shapes or eligible scores are non-finite.
        ImportError: Optimal matching was requested without SciPy.
    """
    if scores.ndim != 2 or eligible.shape != scores.shape or eligible.dtype != np.bool_:
        raise ValueError(
            "Assignment requires a score matrix and an aligned Boolean eligibility matrix"
        )
    weights = scores[eligible].astype(np.float64)
    if not np.isfinite(weights).all():
        raise ValueError("Eligible assignment scores must be finite")
    if optimal:
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError as exc:
            raise ImportError(
                "Install synth-plot[science] for Hungarian matching"
            ) from exc

        count_rows, count_cols = scores.shape
        row, col = linear_sum_assignment(eligible, maximize=True)
        cardinality = int(np.count_nonzero(eligible[row, col]))
        if not cardinality:
            return []

        # Dummy rows and columns allow exactly the number of unmatched vertices
        # found in the first pass, without adding a bonus to the real scores.
        size = count_rows + count_cols - cardinality
        costs = np.full((size, size), np.inf)
        costs[:count_rows, :count_cols][eligible] = -weights
        costs[:count_rows, count_cols:] = 0.0
        costs[count_rows:, :count_cols] = 0.0
        rows, columns = linear_sum_assignment(costs)
        return [
            (int(i), int(j), float(scores[i, j]))
            for i, j in zip(rows, columns, strict=True)
            if i < count_rows and j < count_cols
        ]

    ranked = sorted(
        ((float(scores[i, j]), int(i), int(j)) for i, j in np.argwhere(eligible)),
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
