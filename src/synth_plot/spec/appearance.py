"""Apply label-dependent paint to an existing resolved specification."""

from itertools import product
from typing import Any

from msgspec.structs import asdict, replace

from ..config.appearance import AppearanceRule
from ..config.dataset import matches_labels
from ..config.settings import SplitSpace
from ..render.agg import line_color_identity, stroke_identity
from ..sampling.keys import SampleKey
from .records import THEMES, SampleSpec, Stroke

NO_MARKER = "None"


def appearance_for(
    labels: dict[str, str], rules: tuple[AppearanceRule, ...]
) -> AppearanceRule:
    """Combine matching rules so the last specified field wins."""
    changes: dict[str, Any] = {}
    for rule in rules:
        if matches_labels(labels, rule.when):
            changes.update(
                (name, value)
                for name, value in asdict(rule).items()
                if name != "when" and value is not None
            )
    return AppearanceRule(**changes)


def _palette(space: SplitSpace, rule: AppearanceRule, style: str) -> tuple[str, ...]:
    """Return the active palette, collapsed by effective line color when required."""
    palette = rule.palette or space.drawing.palette or THEMES[style].palette
    if rule.distinct_colors:
        return tuple({line_color_identity(color): color for color in palette}.values())
    return palette


def _colors(
    key: SampleKey, spec: SampleSpec, space: SplitSpace, rule: AppearanceRule
) -> tuple[str, ...]:
    """Return a color for each stroke, optionally without replacement."""
    strokes = spec.appearance.strokes
    if rule.palette is None and not rule.distinct_colors:
        return tuple(stroke.color for stroke in strokes)
    palette = _palette(space, rule, spec.appearance.style)
    if rule.distinct_colors and len(palette) < len(strokes):
        raise ValueError("Dataset appearance has too few distinct colors")
    selected = key.rng("dataset", "color").choice(
        len(palette), size=len(strokes), replace=not rule.distinct_colors
    )
    return tuple(palette[int(i)] for i in selected)


def distinct_pairs(
    space: SplitSpace, rule: AppearanceRule
) -> tuple[tuple[str, str], ...]:
    """Return a pool of visually distinct line and marker pairs."""
    styles = rule.style_weights or space.drawing.line_styles
    markers = rule.markers or space.drawing.markers
    return tuple(
        dict.fromkeys(
            stroke_identity(style, marker) for style, marker in product(styles, markers)
        )
    )


def validate_capacity(
    space: SplitSpace, rule: AppearanceRule, count: int, *, style: str | None = None
) -> None:
    """Reject a pair or color pool smaller than a known curve count."""
    if rule.distinct_pairs and len(distinct_pairs(space, rule)) < count:
        raise ValueError(
            "Dataset appearance has too few distinct style and marker pairs"
        )
    if rule.distinct_colors:
        for name in (style,) if style is not None else space.styles:
            if len(_palette(space, rule, name)) < count:
                raise ValueError("Dataset appearance has too few distinct colors")


def _stroke_pairs(
    key: SampleKey, spec: SampleSpec, space: SplitSpace, rule: AppearanceRule
) -> tuple[tuple[str, str], ...]:
    """Draw style and marker pairs in curve order."""
    strokes = spec.appearance.strokes
    if rule.distinct_pairs:
        pairs = distinct_pairs(space, rule)
        if len(pairs) < len(strokes):
            raise ValueError(
                "Dataset appearance has too few distinct style and marker pairs"
            )
        selected = key.rng("dataset", "stroke", "pair").choice(
            len(pairs), size=len(strokes), replace=False
        )
        return tuple(pairs[int(i)] for i in selected)

    no_markers = (
        rule.no_marker_probability is not None
        and key.rng("dataset", "stroke", "disable-markers").random()
        < rule.no_marker_probability
    )
    styles = tuple(sorted(rule.style_weights or {}))
    weights = tuple((rule.style_weights or {})[name] for name in styles)
    total = sum(weights)
    p = tuple(weight / total for weight in weights)
    pairs_list = []
    for index, stroke in enumerate(strokes):
        path = ("dataset", "stroke", index)
        style = (
            styles[int(key.rng(*path, "style").choice(len(styles), p=p))]
            if styles
            else stroke.style
        )
        marker = _marker(key, path, stroke, style, space, rule, no_markers=no_markers)
        pairs_list.append((style, marker))
    return tuple(pairs_list)


def _marker(
    key: SampleKey,
    path: tuple[str, str, int],
    stroke: Stroke,
    style: str,
    space: SplitSpace,
    rule: AppearanceRule,
    *,
    no_markers: bool,
) -> str:
    """Return the sampled or inherited marker for an eligible stroke."""
    if no_markers or (
        rule.marker_styles is not None
        and stroke_identity(style, NO_MARKER)[0]
        not in {stroke_identity(name, NO_MARKER)[0] for name in rule.marker_styles}
    ):
        return NO_MARKER
    if rule.marker_probability is None and rule.markers is None:
        return stroke.marker
    if (
        rule.marker_probability is not None
        and key.rng(*path, "marker-enabled").random() >= rule.marker_probability
    ):
        return NO_MARKER
    markers = rule.markers or space.drawing.markers
    return str(key.rng(*path, "marker").choice(markers))


def apply_appearance(
    spec: SampleSpec,
    key: SampleKey,
    labels: dict[str, str],
    rules: tuple[AppearanceRule, ...],
    space: SplitSpace,
) -> SampleSpec:
    """Return the spec with conditional strokes and blur recorded for replay."""
    rule = appearance_for(labels, rules)
    width = (
        float(key.rng("dataset", "stroke", "shared-width").uniform(*rule.width_pt))
        if rule.width_pt is not None
        else None
    )
    alpha = (
        float(key.rng("dataset", "stroke", "shared-alpha").uniform(*rule.alpha))
        if rule.alpha is not None
        else None
    )
    strokes = tuple(
        replace(
            stroke,
            color=color,
            style=style,
            marker=marker,
            width=stroke.width if width is None else width,
            alpha=stroke.alpha if alpha is None else alpha,
        )
        for stroke, color, (style, marker) in zip(
            spec.appearance.strokes,
            _colors(key, spec, space, rule),
            _stroke_pairs(key, spec, space, rule),
            strict=True,
        )
    )
    effects = spec.effects
    if rule.blur_px is not None:
        blur = float(key.rng("dataset", "effects", "blur").uniform(*rule.blur_px))
        effects = replace(effects, blur=blur)
    return replace(
        spec, appearance=replace(spec.appearance, strokes=strokes), effects=effects
    )
