"""Assemble deterministic scenes and retain the original sampling API.

Use sample_scene for new generation and build_scene for a scene assembled from
resolved curves during replay.
"""

from collections import Counter

import numpy as np
from msgspec import Struct

from ..config.settings import DEFAULT_SPACE, QualityTier, SplitSpace
from ..sample.coordinates import AxisScale
from ..utils.digest import identity_digest as digest
from .curves import Curve as Curve
from .curves import sample_curve
from .expressions import Expression as Expression
from .keys import SampleKey as SampleKey
from .observations import SampleRejection as SampleRejection
from .rules import draw_selectors, matches, prune
from .rules import validate_rules as validate_rules
from .types import (
    _Complexity,
    _Curves,
    _DrawTrace,
    _Geometry,
    _Provenance,
    _Quality,
    _Rejections,
    _Size,
    _Style,
    _XScale,
    _YScale,
)


class Scene(Struct):
    """Sampled series and chart settings shared by rendering and annotation."""

    style: _Style
    size: _Size
    x_scale: _XScale[AxisScale]
    y_scale: _YScale[AxisScale]
    curves: _Curves[Curve]
    complexity: _Complexity
    provenance: _Provenance
    geometry: _Geometry
    quality: _Quality[QualityTier] = None
    rejections: _Rejections = ()
    draw_trace: _DrawTrace = ()


def _quality_shape(
    key: SampleKey, space: SplitSpace
) -> tuple[QualityTier | None, tuple[int, int] | None]:
    """Draw a quality tier and an image size with its selected aspect ratio.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        space: Sampling and drawing settings for the split.

    Returns:
        A tuple of the selected tier and image size, or two None values.
    """
    quality = None
    quality_size: tuple[int, int] | None = None
    if space.quality and space.sizes == DEFAULT_SPACE.sizes:
        weights = np.asarray([tier.weight for tier in space.quality])
        weights /= weights.max()
        quality = space.quality[
            int(
                key.rng("quality", "tier").choice(
                    len(weights), p=weights / weights.sum()
                )
            )
        ]
        max_side = quality.long_side[1]
        wide, high = space.aspect_ratios[
            int(key.rng("quality", "aspect").integers(len(space.aspect_ratios)))
        ]
        if quality.name == "high":
            max_side = min(max_side, 1080 * max(wide, high) // min(wide, high))
        extent = int(
            key.rng("quality", "pixels").integers(
                quality.long_side[0], max(quality.long_side[0], max_side) + 1
            )
        )
        other = round(extent * min(wide, high) / max(wide, high))
        quality_size = (extent, other) if wide >= high else (other, extent)
    return quality, quality_size


def _axis_variant(
    key: SampleKey,
    path: tuple[str | int, ...],
    axis: str,
    kind: str,
    scales: tuple[AxisScale, ...],
) -> AxisScale:
    """Select one of the configured variants of the requested scale.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        path: Scene address used to derive the scale-selection stream.
        axis: Name of the axis used to derive the random stream.
        kind: Supported name of the selected operation or variant.
        scales: Available typed scale settings for that axis.

    Returns:
        The sampled variant matching the requested scale kind.
    """
    options = [scale for scale in scales if scale.kind == kind]
    return options[int(key.rng(*path, f"{axis}-scale-variant").integers(len(options)))]


def _attempt_curves(
    key: SampleKey,
    path: tuple[str | int, ...],
    space: SplitSpace,
    selectors: dict[str, str],
    y_scale: AxisScale,
    rejected: Counter[str],
    *,
    curve_attempt: int = 0,
) -> list[Curve]:
    """Sample candidate curves while enforcing scene constraints.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        path: Scene address used to derive curve streams.
        space: Sampling and drawing settings for the split.
        selectors: Resolved family, operator, count, and sampling overrides.
        y_scale: Transform for the data y axis.
        rejected: Counter to update with reasons for rejecting candidates.
        curve_attempt: Retry stream for curve parameters only.

    Returns:
        The chart's valid curves, or an empty list after a retryable rejection.

    Raises:
        SampleRejection: A curve failed in a space that does not retry.
    """
    curves: list[Curve] = []
    count = int(
        selectors.get(
            "instances",
            key.rng(*path, "count").integers(
                space.instances[0], space.instances[1] + 1
            ),
        )
    )
    if space.scene_case in ("crossing", "overlap"):
        count = max(2, count)
    retryable = space.provenance is not None or space.node_budget < 511
    if curve_attempt:
        path = (*path, "dataset-candidate", curve_attempt)
    for index in range(count):
        curve_path = (*path, "curve", index)
        source = (
            curves[int(key.rng(*curve_path, "overlap-source").integers(len(curves)))]
            if curves
            and space.scene_case not in ("crossing", "narrow_peak", "aliased_peak")
            and (
                space.scene_case == "overlap"
                or key.rng(*curve_path, "overlap").random() < space.overlap_rate
            )
            else None
        )
        for retry in range(space.attempts):
            draw_path = (*curve_path, retry) if retryable else curve_path
            try:
                curve = sample_curve(
                    key,
                    draw_path,
                    space,
                    selectors,
                    y_scale,
                    source,
                    series=index,
                    grid=(curves[0].x, curves[0].sampling)
                    if curves and space.observation.shared_grid
                    else None,
                )
            except SampleRejection as exc:
                reason = str(exc)
                rejected[reason] += 1
                if not retryable:
                    raise
                continue
            if space.provenance is None:
                break
            lower, upper, buckets = space.provenance
            identity = curve.provenance()
            if space.provenance_salt:
                identity = digest([space.provenance_salt, identity])
            if lower <= int(identity, 16) % buckets < upper:
                break
            rejected["provenance"] += 1
        else:
            break
        curves.append(curve)
    return curves if len(curves) == count else []


def sample_scene(
    key: SampleKey,
    space: SplitSpace,
    *,
    instances: str | None = None,
    assigned_instances: bool = False,
    curve_attempt: int = 0,
) -> Scene:
    """Return a deterministic scene that satisfies the configured sampling rules.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        space: Sampling and drawing settings for the split.
        instances: Assigned count, or None to draw the count.
        assigned_instances: Enable conditions on a finite instance quota.
        curve_attempt: Named retry for curve sampling with fixed layout streams.

    Returns:
        A deterministic scene that satisfies the configured sampling rules.

    Raises:
        ValueError: No candidate satisfies the sampling constraints.
    """
    space = prune(space)
    rejected: Counter[str] = Counter()
    quality, quality_size = _quality_shape(key, space)
    for attempt in range(space.attempts):
        path = (
            ("scene", attempt)
            if space.require
            or space.exclude
            or space.provenance
            or space.node_budget < 511
            else ("scene",)
        )
        selectors = draw_selectors(
            key, path, space, instances=instances, assigned_instances=assigned_instances
        )
        style = selectors["style"]
        size = next(
            (
                size
                for size in space.sizes
                if f"{size[0]}x{size[1]}" == selectors.get("size")
            ),
            quality_size
            or space.sizes[int(key.rng(*path, "size").integers(len(space.sizes)))],
        )
        x_scale = _axis_variant(key, path, "x", selectors["x_scale"], space.x_scales)
        y_scale = _axis_variant(key, path, "y", selectors["y_scale"], space.y_scales)
        curves = _attempt_curves(
            key, path, space, selectors, y_scale, rejected, curve_attempt=curve_attempt
        )
        if not curves:
            continue
        scene = build_scene(style, size, x_scale, y_scale, curves)
        if any(matches(rule, scene) for rule in space.exclude):
            rejected["excluded rule"] += 1
            continue
        if all(matches(rule, scene) for rule in space.require):
            scene.quality = quality if size == quality_size else None
            scene.rejections = tuple(sorted(rejected.items()))
            if space.draws or space.choices:
                scene.draw_trace = tuple(sorted(selectors.items()))
            return scene
        rejected["required rule"] += 1
    raise SampleRejection(
        f"Could not sample {key.split}[{key.index}] in {space.attempts} attempts: {dict(rejected)}"
    )


def build_scene(
    style: str,
    size: tuple[int, int],
    x_scale: AxisScale,
    y_scale: AxisScale,
    curves: list[Curve],
) -> Scene:
    """Return a scene rebuilt from resolved curves, style, and scales.

    Args:
        style: Plot style name or filter.
        size: Dimensions as (width, height) unless specified otherwise.
        x_scale: Transform for the data x axis.
        y_scale: Transform for the data y axis.
        curves: Resolved curves in original series order.

    Returns:
        A scene rebuilt from resolved curves, style, and scales.
    """
    return Scene(
        style,
        size,
        x_scale,
        y_scale,
        curves,
        max(len(curve.expression.nodes()) for curve in curves),
        digest(sorted(curve.provenance() for curve in curves)),
        digest(sorted(curve.geometry() for curve in curves)),
    )
