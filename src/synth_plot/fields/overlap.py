"""Measure continuous curve footprints in the rendered image plane."""

from itertools import combinations
from math import ceil, floor

import numpy as np
from msgspec import Struct

from ..config.overlap import OverlapSettings
from ..config.types import FontRegistry
from ..sample.types import Points
from ..spec.records import SampleSpec
from .paths import densify_path

MAX_MASK_PIXELS = 8_000_000
MAX_PATH_POINTS = 100_000


class EmptyFootprint(ValueError):
    """At least one curve has no pixels eligible for measurement."""


class OverlapMeasurement(Struct, frozen=True):
    """Mean nearby fraction and number of connected pair intersections."""

    score: float
    regions: int
    pairs: int


def measurement_backend() -> str:
    """Return the measurement backend version for archive identity."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("scipy")
    except PackageNotFoundError as exc:
        raise ImportError("Measured overlap requires synth-plot[metrics]") from exc


def _footprint_window(
    points: Points,
    shape: tuple[int, int],
    bounds: tuple[float, float, float, float],
    radius: float,
) -> tuple[int, int, int, int]:
    """Bound the footprint by the plot, expanded path, and canvas.

    Returns:
        Start and stop indices for rows, then columns.
    """
    left, top, right, bottom = bounds
    minimum = np.maximum(points.min(axis=0) - radius, (left, top))
    maximum = np.minimum(points.max(axis=0) + radius, (right, bottom))
    height, width = shape
    start_x = max(0, ceil(float(minimum[0]) - 0.5))
    stop_x = min(width, floor(float(maximum[0]) - 0.5) + 1)
    start_y = max(0, ceil(float(minimum[1]) - 0.5))
    stop_y = min(height, floor(float(maximum[1]) - 0.5) + 1)
    return start_y, stop_y, start_x, stop_x


def footprint(
    vertices: Points,
    shape: tuple[int, int],
    bounds: tuple[float, float, float, float],
    radius: float,
    step: float,
) -> np.ndarray:
    """Mark plot pixel centers within a radius of the sampled native path."""
    from scipy.spatial import cKDTree

    points, _ = densify_path(vertices, step, max_points=MAX_PATH_POINTS)
    mask = np.zeros(shape, dtype=bool)
    if not len(points):
        return mask
    start_y, stop_y, start_x, stop_x = _footprint_window(points, shape, bounds, radius)
    if start_x >= stop_x or start_y >= stop_y:
        return mask
    tree = cKDTree(points)
    rows_per_chunk = max(1, 32_768 // (stop_x - start_x))
    for start in range(start_y, stop_y, rows_per_chunk):
        stop = min(start + rows_per_chunk, stop_y)
        row, col = np.mgrid[start:stop, start_x:stop_x]
        query = np.column_stack((col.ravel() + 0.5, row.ravel() + 0.5))
        distance, _ = tree.query(
            query, distance_upper_bound=np.nextafter(radius, float("inf")), workers=1
        )
        mask[start:stop, start_x:stop_x] = distance.reshape(row.shape) <= radius
    return mask


def measure_footprints(masks: np.ndarray, proximity_px: float) -> OverlapMeasurement:
    """Return proximity and 8-connected pair intersections for Boolean masks."""
    from scipy.ndimage import distance_transform_edt, label

    counts = masks.sum(axis=(1, 2))
    if len(masks) < 2 or not counts.all():
        raise EmptyFootprint("Overlap requires two or more nonempty curve footprints")
    totals = masks.sum(axis=0)
    nearby = []
    for mask, count in zip(masks, counts, strict=True):
        other = totals > mask
        distances = distance_transform_edt(~other)
        nearby.append(float(np.count_nonzero(distances[mask] <= proximity_px) / count))
    connected = np.ones((3, 3), dtype=bool)
    regions = sum(
        label(first & second, structure=connected)[1]
        for first, second in combinations(masks, 2)
    )
    return OverlapMeasurement(
        float(np.mean(nearby)), regions, len(masks) * (len(masks) - 1) // 2
    )


def measure_overlap(
    spec: SampleSpec,
    settings: OverlapSettings,
    *,
    font_assets: FontRegistry | None = None,
) -> OverlapMeasurement | None:
    """Measure a replay spec. Return None when there is only one curve."""
    from ..render import render
    from ..spec.replay import scene_from_spec

    count = len(spec.content.curves)
    if count < 2:
        return None
    width, height = spec.content.size
    if width * height * count > MAX_MASK_PIXELS:
        raise ValueError("Overlap measurement exceeds the curve-pixel budget")
    rendered = render(
        scene_from_spec(spec),
        spec,
        layers=False,
        centerline=False,
        unclipped=False,
        geometric=False,
        anatomy=False,
        font_assets=font_assets,
        paths_only=True,
    )
    bounds = rendered.coordinates.plot_bounds
    if bounds is None:
        raise ValueError("Overlap measurement requires plot bounds")
    masks = np.empty((count, height, width), dtype=bool)
    for index, (path, stroke) in enumerate(
        zip(rendered.vertices, spec.appearance.strokes, strict=True)
    ):
        radius = max(1, stroke.width * spec.appearance.dpi / 144)
        masks[index] = footprint(
            path, (height, width), bounds, radius, settings.step_px
        )
    return measure_footprints(masks, settings.proximity_px)
