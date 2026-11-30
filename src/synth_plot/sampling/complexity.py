"""Measure chart complexity against a frozen training reference pool.

Use difficulty to assign the calibrated level of a resolved spec without
rendering it. The same scale selects curriculum indices.
"""

from __future__ import annotations

from bisect import bisect_right
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
from msgspec.json import decode as decode_json

from ..config.defaults import resource
from ..sample.types import JSON

if TYPE_CHECKING:
    from ..dataset import Generator
    from ..spec.records import SampleSpec


def components(spec: SampleSpec) -> tuple[int, float, int]:
    """Measure tree size, normalized path length, and visual elements.

    Args:
        spec: Resolved specification for one chart.

    Returns:
        Tree node count, normalized path length, and count of visual elements.
    """
    mathematical = max(len(curve.expression.nodes()) for curve in spec.content.curves)
    geometric = 0.0
    for resolved in spec.content.curves:
        curve = resolved.build()
        y = spec.content.y_scale.forward(curve.values())
        x = spec.content.x_scale.forward(curve.x)
        pieces = ~curve.breaks & curve.observed[:-1] & curve.observed[1:]
        geometric += float(
            np.sum(
                np.hypot(
                    np.diff(x)[pieces] / max(float(np.ptp(x)), 1e-9),
                    np.diff(y)[pieces] / max(float(np.ptp(y)), 1e-9),
                )
            )
        )
    paint = spec.appearance
    visual = (
        len(paint.strokes)
        + sum(stroke.marker != "None" for stroke in paint.strokes)
        + sum(curve.band + curve.errorbar for curve in spec.content.curves)
        + int(paint.grid_axis != "none")
        + int(paint.legend_location is not None)
        + int(paint.occluder is not None)
        + int(paint.annotation is not None)
    )
    return mathematical, geometric, visual


def score(values: tuple[int, float, int]) -> float:
    """Combine the three dimensionless complexity measures.

    Args:
        values: Values to process in their input order.

    Returns:
        The dimensionless score before calibration.
    """
    mathematical, geometric, visual = values
    return mathematical + geometric + visual / 2


@cache
def calibration() -> tuple[int, tuple[float, ...]]:
    """Load the version and cutoffs for the training reference.

    Returns:
        The calibration version and four ascending score cutoffs.
    """
    data = decode_json(resource("assets/references/complexity.json").read_bytes())
    return int(data["version"]), tuple(float(value) for value in data["cutoffs"])


def difficulty(spec: SampleSpec) -> dict[str, JSON]:
    """Describe difficulty on the calibrated five-level scale.

    Args:
        spec: Resolved specification for one chart.

    Returns:
        Component values, combined score, and calibrated level in a JSON
        dictionary.
    """
    values = components(spec)
    mathematical, geometric, visual = values
    combined = score(values)
    version, thresholds = calibration()
    return {
        "mathematical": mathematical,
        "geometric": geometric,
        "visual": visual,
        "score": combined,
        "calibration": version,
        "level": bisect_right(thresholds, combined) + 1,
    }


def curriculum_indices(source: Generator, count: int, *, max_level: int) -> list[int]:
    """Select the prefix indices up to one calibrated difficulty level.

    Args:
        source: Generator that resolves the training prefix.
        count: Number of prefix indices to consider.
        max_level: Maximum calibrated difficulty level to accept.

    Returns:
        Sample indices from the requested prefix in ascending order.

    Raises:
        ValueError: The count or maximum difficulty level is invalid.
    """
    if count < 0 or not 1 <= max_level <= 5:
        raise ValueError("Count must be nonnegative and max_level must be from 1 to 5")
    thresholds = calibration()[1]
    return [
        index
        for index in range(count)
        if bisect_right(thresholds, score(components(source.spec(index)))) < max_level
    ]
