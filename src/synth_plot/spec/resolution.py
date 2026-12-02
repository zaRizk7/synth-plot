"""Resolve generation settings into reproducible sample specifications."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from msgspec import to_builtins

from ..config.fonts import identify_font
from ..config.settings import DEFAULT_SPACE, SplitSpace, space_settings
from ..sampling import Scene, sample_scene
from ..sampling.keys import SampleKey
from ..utils.digest import identity_digest
from .records import (
    BASE_SCHEMA_VERSION,
    BASE_SEMANTICS_VERSION,
    PRECISE_LOGIT_SEMANTICS,
    SPEC_SCHEMA_VERSION,
    THEMES,
    Appearance,
    ContentSpec,
    CurveSpec,
    Effects,
    SampleSpec,
    Stroke,
)

if TYPE_CHECKING:
    from ..config.records import Config


def _content_spec(scene: Scene, space: SplitSpace) -> ContentSpec:
    """Capture the sampled scene content required for replay.

    Args:
        scene: Chart layout and sampled curves.
        space: Sampling and drawing settings for the split.

    Returns:
        Resolved series, scales, and chart presentation.
    """
    return ContentSpec(
        scene.size,
        scene.x_scale,
        scene.y_scale,
        tuple(
            CurveSpec(
                curve.expression,
                curve.sampling,
                tuple(curve.x.tolist()),
                curve.amplitude,
                curve.offset,
                tuple(curve.observed.tolist()),
                tuple(curve.breaks.tolist()),
                curve.gap,
                curve.uncertainty,
                curve.errorbar,
                curve.band,
                curve.domain,
                None if curve.noise is None else tuple(curve.noise.tolist()),
                curve.uncertainty_upper,
            )
            for curve in scene.curves
        ),
        space.reverse_x,
        space.reverse_y,
        scene.quality.name if scene.quality is not None else None,
        space.scene_case,
        scene.rejections,
        scene.draw_trace,
        space.presentation,
    )


def _stroke_specs(
    key: SampleKey, scene: Scene, space: SplitSpace, palette: tuple[str, ...]
) -> tuple[Stroke, ...]:
    """Resolve one stroke and marker for each curve in scene order.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        scene: Chart layout and sampled curves.
        space: Sampling and drawing settings for the split.
        palette: Resolved nonempty palette in series color order.

    Returns:
        Strokes in original curve order.
    """
    drawing = space.drawing
    strokes: list[Stroke] = []
    for index, curve in enumerate(scene.curves):
        path = ("stroke", index)
        marker = str(key.rng(*path, "marker").choice(drawing.markers))
        if marker == "None" and not np.any(
            ~curve.breaks & curve.observed[:-1] & curve.observed[1:]
        ):
            marker = "o"
        strokes.append(
            Stroke(
                color=palette[
                    (index + int(key.rng(*path, "color").integers(len(palette))))
                    % len(palette)
                ],
                style=str(key.rng(*path, "style").choice(drawing.line_styles)),
                marker=marker,
                marker_size=float(
                    key.rng(*path, "marker-size").uniform(*drawing.marker_size)
                ),
                width=float(key.rng(*path, "width").uniform(*drawing.line_width)),
                alpha=float(key.rng(*path, "alpha").choice(drawing.line_alpha)),
                antialias=bool(key.rng(*path, "antialias").choice(space.antialias)),
            )
        )
    return tuple(strokes)


def _appearance_spec(key: SampleKey, scene: Scene, space: SplitSpace) -> Appearance:
    """Resolve chart layout and paint from their independent streams.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        scene: Chart layout and sampled curves.
        space: Sampling and drawing settings for the split.

    Returns:
        Resolved styling, layout, strokes, and optional foreground artists.
    """
    drawing = space.drawing
    quality = scene.quality
    dpi = (
        float(key.rng("quality", "dpi").uniform(*quality.dpi))
        if quality is not None and drawing.dpi == DEFAULT_SPACE.drawing.dpi
        else drawing.dpi
    )
    theme = THEMES[scene.style]
    left = float(key.rng("layout", "left").uniform(*drawing.left_margin))
    bottom = float(key.rng("layout", "bottom").uniform(*drawing.bottom_margin))
    font_choice = int(key.rng("layout", "font").integers(len(drawing.fonts)))
    palette = drawing.palette or theme.palette
    labels = drawing.labels[int(key.rng("labels").integers(len(drawing.labels)))]
    if scene.x_scale.kind == "date":
        labels = (labels[0], "Date", "1", labels[3], labels[4])
    return Appearance(
        style=scene.style,
        dpi=dpi,
        axes=(left, bottom, drawing.right_edge - left, drawing.top_edge - bottom),
        background=theme.background,
        panel=theme.panel,
        ink=theme.ink,
        frame=theme.frame,
        font=drawing.fonts[font_choice] or theme.font,
        font_size=min(
            float(key.rng("layout", "font-size").uniform(*drawing.font_size)),
            min(scene.size) / 16,
        ),
        labels=labels,
        grid_axis=theme.grid_axis
        if key.rng("grid").random() < drawing.grid_rate
        else "none",
        grid_color=theme.grid,
        grid_style=theme.grid_style,
        grid_width=drawing.grid_width,
        strokes=_stroke_specs(key, scene, space, palette),
        band_alpha=drawing.band_alpha,
        errorbar_alpha=drawing.errorbar_alpha,
        errorbar_width=drawing.errorbar_width,
        errorbar_stride=drawing.errorbar_stride,
        errorbar_cap_size=drawing.errorbar_cap_size,
        log_uncertainty_limit=drawing.log_uncertainty_limit,
        x_limits=(
            float(key.rng("clip", "left").uniform(*drawing.clip_left)),
            float(key.rng("clip", "right").uniform(*drawing.clip_right)),
        )
        if key.rng("clip", "enabled").random() < space.clip_rate
        else None,
        legend_location=drawing.legend_locations[
            int(key.rng("legend", "location").integers(len(drawing.legend_locations)))
        ]
        if key.rng("legend", "enabled").random() < drawing.legend_rate
        else None,
        legend_alpha=drawing.legend_alpha,
        occluder=(
            float(key.rng("occluder", "x").uniform(*drawing.occluder_x)),
            float(key.rng("occluder", "y").uniform(*drawing.occluder_y)),
            float(key.rng("occluder", "width").uniform(*drawing.occluder_width)),
            float(key.rng("occluder", "height").uniform(*drawing.occluder_height)),
        )
        if key.rng("occluder", "enabled").random() < space.occlusion_rate
        else None,
        occluder_alpha=drawing.occluder_alpha,
        annotation_position=drawing.annotation_position,
        annotation=drawing.annotation_text
        if key.rng("annotation").random() < drawing.annotation_rate
        else None,
    )


def _effects_spec(key: SampleKey, scene: Scene, space: SplitSpace) -> Effects:
    """Resolve the pixel effects and the seed for channel noise.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        scene: Chart layout and sampled curves.
        space: Sampling and drawing settings for the split.

    Returns:
        Resolved blur, noise, and compression for the sampled chart.
    """
    quality = scene.quality
    blur_range = (
        quality.blur
        if quality is not None and space.blur == DEFAULT_SPACE.blur
        else space.blur
    )
    noise_range = (
        quality.noise
        if quality is not None and space.noise == DEFAULT_SPACE.noise
        else space.noise
    )
    jpeg_range = (
        quality.jpeg
        if quality is not None and space.jpeg_quality == DEFAULT_SPACE.jpeg_quality
        else space.jpeg_quality
    )
    return Effects(
        float(key.rng("effects", "blur").uniform(*blur_range)),
        float(key.rng("effects", "noise").uniform(*noise_range)),
        key.entropy("effects", "noise-array"),
        None
        if jpeg_range is None
        else int(key.rng("effects", "jpeg").integers(jpeg_range[0], jpeg_range[1] + 1)),
    )


def resolve(
    key: SampleKey, space: SplitSpace, *, scene: Scene | None = None
) -> SampleSpec:
    """Sample content, appearance, and effects through independent streams.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        space: Sampling and drawing settings for the split.
        scene: Previously sampled scene at this key, when available.

    Returns:
        The canonical spec before rendering or target derivation.
    """
    if scene is None:
        scene = sample_scene(key, space)
    content = _content_spec(scene, space)
    appearance = _appearance_spec(key, scene, space)
    effects = _effects_spec(key, scene, space)
    drawing = space.drawing
    font_asset = (
        identify_font(appearance.font, drawing.font_files)
        if appearance.font in drawing.font_files
        else None
    )
    settings = space_settings(space, include_font_paths=False)
    if not space.provenance_salt:
        settings.pop("provenance_salt")
    if not space.draws:
        settings.pop("draws")
    return SampleSpec(
        key.split,
        key.index,
        key.subset,
        identity_digest(
            [
                settings,
                to_builtins({name: THEMES[name] for name in space.styles}),
            ]
        ),
        content,
        appearance,
        effects,
        space.sample_step,
        schema_version=SPEC_SCHEMA_VERSION if font_asset else BASE_SCHEMA_VERSION,
        semantics_version=PRECISE_LOGIT_SEMANTICS
        if "logit" in (content.x_scale.kind, content.y_scale.kind)
        else BASE_SEMANTICS_VERSION,
        font_asset=font_asset,
    )


def resolve_sample(
    config: Config, *, split: str, index: int, subset: str | None = None
) -> SampleSpec:
    """Resolve a sample from the effective configuration and its root seed.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        split: Name of the generation or evaluation split.
        index: Zero-based sample index.
        subset: Named evaluation reservation or selector.

    Returns:
        The spec for the requested indexed sample.
    """
    return config.generator(split=split, subset=subset).spec(index)
