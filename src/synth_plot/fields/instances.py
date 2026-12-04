"""Derive per-instance paths, point flags, and mathematical attributes.

Use derive_instance with one resolved series index and the matching native
geometry and coverage layers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..sample.records import Instance
from ..sample.types import JSON, Array, Points
from .paths import MAX_PATH_POINTS, densify_path

if TYPE_CHECKING:
    from ..render.layers import RenderResult
    from ..sampling import Scene
    from ..sampling.curves import Curve
    from ..spec.records import SampleSpec


def _attributes(
    curve: Curve,
    observations: Points,
    mathematics: bool,
    stroke: dict[str, JSON],
) -> dict[str, JSON]:
    """Collect curve metadata from observations, expressions, and stroke settings.

    Args:
        curve: One sampled expression and its observation data.
        observations: Observed data points or observation count bounds.
        mathematics: Include expression and analytic metadata when true.
        stroke: Resolved style for one plotted series.

    Returns:
        The JSON-compatible attributes for one series.
    """
    y = observations[curve.observed, 1]
    attributes: dict[str, JSON] = {
        "sampling": curve.sampling,
        "count": len(y),
        "domain": [float(curve.x[0]), float(curve.x[-1])],
        "mean": float(y.mean()),
        "standard_deviation": float(y.std()),
        "observed_range": [float(y.min()), float(y.max())],
        "stroke": stroke,
        "error_bars": curve.errorbar,
        "uncertainty_band": curve.band,
    }
    if mathematics:
        attributes.update(
            {
                "expression": curve.expression.metadata(),
                "composition": curve.expression.structure(),
                "amplitude": curve.amplitude,
                "offset": curve.offset,
                "gap": list(curve.gap) if curve.gap else None,
                "nodes": len(curve.expression.nodes()),
                "derivative": list[JSON](curve.derivatives()),
                "uncertainty": curve.uncertainty
                if curve.errorbar or curve.band
                else None,
                "missing_count": int(np.count_nonzero(~curve.observed)),
            }
        )
    return attributes


def _path_visibility(
    points: Points,
    bounds: tuple[float, float, float, float],
    overlap: Array,
    transmittance: Array,
) -> tuple[Array, Array, Array]:
    """Look up visibility and clipping for points on the path.

    Returns:
        Clipping flags, foreground weights, and overlap flags.
    """
    height, width = transmittance.shape
    left, top, right, bottom = bounds
    px, py = points.T
    clipped = (
        (px < max(0, left))
        | (px >= min(width, right))
        | (py < max(0, top))
        | (py >= min(height, bottom))
    )
    row = np.clip(np.floor(py).astype(int), 0, height - 1)
    col = np.clip(np.floor(px).astype(int), 0, width - 1)
    weight = np.where(clipped, 0, transmittance[row, col])
    return clipped, weight, (~clipped) & overlap[row, col]


def derive_instance(
    scene: Scene,
    spec: SampleSpec,
    render: RenderResult,
    index: int,
    bounds: tuple[float, float, float, float],
    overlap: Array,
    transmittance: Array,
    requested: set[str],
) -> Instance:
    """Compute one instance against the foreground transmittance.

    Args:
        scene: Chart layout and sampled curves.
        spec: Resolved specification for one chart.
        render: Native image, coordinate mapping, and raster layers.
        index: Zero-based sample index.
        bounds: Extent of the plot in top-left image coordinates.
        overlap: Raster that marks observably overlapping instances.
        transmittance: Fraction of foreground coverage that remains visible at
            each pixel.
        requested: Names of the requested output fields.

    Returns:
        An instance with native paths, annotations, and visibility.

    Raises:
        ValueError: The path exceeds the resampling point limit.
    """
    vertical = spec.content.presentation == "vertical_time"
    curve = scene.curves[index]
    points, edges = densify_path(
        render.vertices[index], spec.sample_step, max_points=MAX_PATH_POINTS
    )
    clipped, weight, ambiguous = _path_visibility(
        points, bounds, overlap, transmittance
    )
    attributes = _attributes(
        curve,
        render.observations[index][:, ::-1] if vertical else render.observations[index],
        "mathematics" in requested,
        render.strokes[index],
    )
    if "mathematics" in requested:
        attributes["expression_analysis"] = curve.expression.analysis()
        if curve.noise is not None:
            attributes["latent_values"] = curve.evaluate(curve.x).tolist()
        if curve.uncertainty_upper is not None and (curve.band or curve.errorbar):
            attributes["uncertainty_upper"] = curve.uncertainty_upper
    gap = np.zeros(curve.breaks.shape, dtype=bool)
    if curve.gap is not None:
        u = curve.normalize(curve.x)
        gap = (u[:-1] < curve.gap[1]) & (u[1:] > curve.gap[0])
    attributes["break_reasons"] = [
        "gap"
        if interval
        else "discontinuity"
        if jump
        else "missing"
        if missing
        else None
        for interval, jump, missing in zip(
            gap,
            curve.breaks,
            ~curve.observed[:-1] | ~curve.observed[1:],
            strict=True,
        )
    ]
    return Instance(
        id=index + 1,
        observations_data=render.observations[index],
        observations_image=render.observations_image[index],
        observed=curve.observed,
        path_data=render.coordinates.to_data(points),
        path_image=points,
        edges=edges,
        visible=(~clipped) & (weight > 0.05),
        clipped=clipped,
        ambiguous=ambiguous,
        visibility=weight,
        observation_count=len(curve.observed),
        attributes=attributes,
    )
