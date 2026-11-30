"""Derive per-instance paths, point flags, and mathematical attributes.

Use derive_instance with one resolved series index and the matching native
geometry and coverage layers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..sample.records import Instance
from ..sample.types import JSON, Array, Points
from .paths import densify_path

if TYPE_CHECKING:
    from ..render.layers import RenderResult
    from ..sampling import Scene
    from ..sampling.curves import Curve
    from ..spec.records import SampleSpec


def _attributes(
    curve: Curve, observations: Points, mathematics: bool, stroke: dict[str, JSON]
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
        x = curve.x
        derivatives = (curve.evaluate(x + 1e-5) - curve.evaluate(x - 1e-5)) / 2e-5
        branches: list[Points] = []
        curve.expression.evaluate(curve.normalize(x, 1e-5), branches)
        other: list[Points] = []
        curve.expression.evaluate(curve.normalize(x, -1e-5), other)
        valid = np.ones(x.shape, dtype=bool)
        for left, right in zip(branches, other, strict=True):
            valid &= left == right
        attributes.update(
            {
                "expression": curve.expression.metadata(),
                "composition": curve.expression.structure(),
                "amplitude": curve.amplitude,
                "offset": curve.offset,
                "gap": list(curve.gap) if curve.gap else None,
                "nodes": len(curve.expression.nodes()),
                "derivative": [
                    float(value) if ok else None
                    for value, ok in zip(derivatives, valid, strict=True)
                ],
                "uncertainty": curve.uncertainty
                if curve.errorbar or curve.band
                else None,
                "missing_count": int(np.count_nonzero(~curve.observed)),
            }
        )
    return attributes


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
    """
    height, width = render.image.shape[:2]
    vertical = spec.content.presentation == "vertical_time"
    left, bottom, right, top = bounds
    curve = scene.curves[index]
    points, edges = densify_path(render.vertices[index], spec.sample_step)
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
    attributes = _attributes(
        curve,
        render.observations[index][:, ::-1] if vertical else render.observations[index],
        "mathematics" in requested,
        render.strokes[index],
    )
    if spec.semantics_version >= "0.3" and "mathematics" in requested:
        attributes["expression_analysis"] = curve.expression.analysis(legacy=True)
        if curve.noise is not None:
            attributes["latent_values"] = curve.evaluate(curve.x).tolist()
        if curve.uncertainty_upper is not None and (curve.band or curve.errorbar):
            attributes["uncertainty_upper"] = curve.uncertainty_upper
    if spec.semantics_version > "0.1":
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
        ambiguous=(~clipped) & overlap[row, col],
        visibility=weight,
        observation_count=len(curve.observed),
        attributes=attributes,
    )
