"""Select and report a resolved specification for finite generation."""

from collections.abc import Callable
from fractions import Fraction
from typing import Literal

import numpy as np
from msgspec import Struct
from msgspec.structs import replace

from ..config.dataset import matches_labels
from ..config.overlap import OverlapRule, OverlapSettings, Placement
from ..config.types import FontRegistry
from ..fields.overlap import EmptyFootprint, OverlapMeasurement, measure_overlap
from ..fields.paths import PathPointLimitError
from ..sampling import SampleRejection
from ..sampling.keys import SampleKey
from .records import CurveSpec, SampleSpec


class DatasetResult(Struct, frozen=True):
    """Assigned labels, selected spec, and optional overlap measurement."""

    spec: SampleSpec
    labels: dict[str, str]
    overlap_rule: str | None = None
    overlap_status: Literal["not_applicable", "matched", "miss"] = "not_applicable"
    measurement: OverlapMeasurement | None = None
    attempts: int = 0
    selected_attempt: int | None = None


def overlap_rule(
    labels: dict[str, str], settings: OverlapSettings | None
) -> OverlapRule | None:
    """Return the first configured overlap rule that matches the assignment."""
    if settings is None:
        return None
    return next(
        (rule for rule in settings.rules if matches_labels(labels, rule.when)), None
    )


def validate_placement_axis(kind: str) -> None:
    """Require a linear axis for affine response placement."""
    if kind != "linear":
        raise ValueError("Overlap placement requires a linear response axis")


def place_curves(
    spec: SampleSpec, placement: Placement, key: SampleKey, attempt: int
) -> SampleSpec:
    """Apply affine response placement and preserve the resulting values for replay.

    Raises:
        ValueError: The response axis is nonlinear or a second-curve offset is
            set for a chart with fewer than two curves.
    """
    curves = spec.content.curves
    validate_placement_axis(spec.content.y_scale.kind)
    if placement.second_offset is not None and len(curves) < 2:
        raise ValueError("A second-curve offset requires at least two curves")
    rng = key.rng("dataset", "overlap", "placement", attempt)
    centers = np.arange(len(curves), dtype=float) * placement.spacing
    centers += rng.uniform(*placement.center, len(curves))
    if placement.second_offset is not None:
        centers[1] = rng.uniform(*placement.second_offset)
    rng.shuffle(centers)
    spans = rng.uniform(*placement.span, len(curves))
    placed = []
    for curve, center, span in zip(curves, centers, spans, strict=True):
        placed.append(_place_curve(curve, float(center), float(span)))
    return replace(spec, content=replace(spec.content, curves=tuple(placed)))


def _place_curve(curve: CurveSpec, center: float, span: float) -> CurveSpec:
    """Return one curve moved to the requested response band."""
    values = curve.build().values()
    valid = values[np.asarray(curve.observed) & np.isfinite(values)]
    if not len(valid):
        raise EmptyFootprint("Overlap placement requires finite observed values")
    low, high = float(valid.min()), float(valid.max())
    scale = span / (high - low) if low < high else 1.0
    return replace(
        curve,
        amplitude=curve.amplitude * scale,
        offset=center + (curve.offset - (low / 2 + high / 2)) * scale,
        noise=None
        if curve.noise is None
        else tuple(value * scale for value in curve.noise),
        uncertainty=curve.uncertainty * scale,
        uncertainty_upper=None
        if curve.uncertainty_upper is None
        else curve.uncertainty_upper * scale,
    )


def overlap_matches(measurement: OverlapMeasurement, rule: OverlapRule) -> bool:
    """Return whether all bounds in at least one band pass."""
    return any(
        band.score[0] <= measurement.score <= band.score[1]
        and measurement.regions >= band.min_regions
        and (band.max_regions is None or measurement.regions <= band.max_regions)
        and measurement.regions / measurement.pairs >= band.min_regions_per_pair
        for band in rule.bands
    )


def overlap_loss(
    measurement: OverlapMeasurement, rule: OverlapRule, region_penalty: float
) -> Fraction:
    """Return the smallest weighted distance to an allowed band."""
    penalty = Fraction(region_penalty)
    return min(
        Fraction(
            max(
                0.0,
                band.score[0] - measurement.score,
                measurement.score - band.score[1],
            )
        )
        + penalty
        * Fraction(
            max(
                0.0,
                band.min_regions - measurement.regions,
                measurement.regions
                - (
                    band.max_regions
                    if band.max_regions is not None
                    else measurement.regions
                ),
                band.min_regions_per_pair - measurement.regions / measurement.pairs,
            )
        )
        for band in rule.bands
    )


def select_overlap(
    template: SampleSpec,
    candidate: Callable[[int], SampleSpec],
    labels: dict[str, str],
    settings: OverlapSettings,
    rule: OverlapRule,
    key: SampleKey,
    font_assets: FontRegistry,
) -> DatasetResult:
    """Return the first match or apply the configured policy to the closest result."""
    if len(template.content.curves) < 2:
        return DatasetResult(template, labels, rule.name)
    best: DatasetResult | None = None
    best_loss: Fraction | None = None
    for attempt in range(settings.attempts):
        try:
            spec = template if attempt == 0 else candidate(attempt)
            if rule.placement is not None:
                spec = place_curves(spec, rule.placement, key, attempt)
            observed = measure_overlap(spec, settings, font_assets=font_assets)
        except (EmptyFootprint, PathPointLimitError, SampleRejection):
            continue
        if observed is None:
            continue
        if overlap_matches(observed, rule):
            return DatasetResult(
                spec, labels, rule.name, "matched", observed, attempt + 1, attempt
            )
        loss = overlap_loss(observed, rule, settings.region_penalty)
        if best_loss is None or loss < best_loss:
            best = DatasetResult(
                spec, labels, rule.name, "miss", observed, settings.attempts, attempt
            )
            best_loss = loss
    if best is not None and settings.on_miss == "keep":
        return best
    detail = "no measurable candidate" if best is None else "no candidate matched"
    raise ValueError(
        f"Overlap rule {rule.name!r} for {key.split}[{key.index}]: "
        f"{detail} in {settings.attempts} attempts"
    )
