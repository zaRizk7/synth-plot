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

        # Each eligible pair adds more than any possible difference in score sums.
        objective = np.zeros(scores.shape)
        scale = max(1.0, float(np.abs(weights).max(initial=0)))
        objective[eligible] = weights / scale + 2 * min(scores.shape) + 1
        rows, columns = linear_sum_assignment(objective, maximize=True)
        return [
            (int(i), int(j), float(scores[i, j]))
            for i, j in zip(rows, columns, strict=True)
            if eligible[i, j]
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
