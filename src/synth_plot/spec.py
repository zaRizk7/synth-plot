"""Resolve and replay line charts through a versioned sample specification."""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING, Literal

import msgspec
import numpy as np

from .defaults import GENERATION_DEFAULTS
from .font_assets import FontAsset, FontRegistry, identify_font
from .model import (
    JSON,
    AxisScale,
    LegendLocation,
    Presentation,
    Profile,
    Sample,
    SplitSpace,
    space_settings,
)
from .sampling import Curve, Expression, SampleKey, build_scene, digest, sample_scene

if TYPE_CHECKING:
    from .config import Config

BASE_SCHEMA_VERSION: Literal["0.6"] = "0.6"
SPEC_SCHEMA_VERSION: Literal["0.7"] = "0.7"
SEMANTICS_VERSION = "0.3"
ARCHIVE_SCHEMA = 1
_SUPPORTED_VERSIONS = {
    "0.1": "0.1",
    "0.2": "0.2",
    "0.3": "0.3",
    "0.4": "0.3",
    "0.5": "0.3",
    BASE_SCHEMA_VERSION: SEMANTICS_VERSION,
    SPEC_SCHEMA_VERSION: SEMANTICS_VERSION,
}


class Theme(msgspec.Struct, frozen=True):
    background: str
    panel: str
    ink: str
    grid: str
    palette: tuple[str, ...]
    font: str
    frame: bool
    grid_axis: Literal["both", "x", "y", "none"]
    grid_style: str


THEMES = msgspec.convert(GENERATION_DEFAULTS["themes"], type=dict[str, Theme])


class CurveSpec(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    expression: Expression
    sampling: str
    x: tuple[float, ...]
    amplitude: float
    offset: float
    observed: tuple[bool, ...]
    breaks: tuple[bool, ...]
    gap: tuple[float, float] | None
    uncertainty: float
    errorbar: bool
    band: bool
    domain: tuple[float, float]
    noise: tuple[float, ...] | None = None
    uncertainty_upper: float | None = None

    def build(self) -> Curve:
        """Build the arrays required by the chart and targets."""
        return Curve(
            self.expression,
            self.sampling,
            np.asarray(self.x),
            self.amplitude,
            self.offset,
            np.asarray(self.observed),
            np.asarray(self.breaks),
            self.gap,
            self.uncertainty,
            self.errorbar,
            self.band,
            self.domain,
            None if self.noise is None else np.asarray(self.noise),
            self.uncertainty_upper,
        )


class ContentSpec(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    size: tuple[int, int]
    x_scale: AxisScale
    y_scale: AxisScale
    curves: tuple[CurveSpec, ...]
    reverse_x: bool = False
    reverse_y: bool = False
    quality: Literal["low", "medium", "high"] | None = None
    scene_case: str = "random"
    rejections: tuple[tuple[str, int], ...] = ()
    draw_trace: tuple[tuple[str, str], ...] = ()
    presentation: Presentation = "standard"


class Stroke(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    color: str
    style: str
    marker: str
    marker_size: float
    width: float
    alpha: float
    antialias: bool


class Appearance(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    style: str
    dpi: float
    axes: tuple[float, float, float, float]
    background: str
    panel: str
    ink: str
    frame: bool
    font: str
    font_size: float
    labels: tuple[str, str, str, str, str]
    grid_axis: Literal["both", "x", "y", "none"]
    grid_color: str
    grid_style: str
    grid_width: float
    strokes: tuple[Stroke, ...]
    band_alpha: float
    errorbar_alpha: float
    errorbar_width: float
    errorbar_stride: int
    errorbar_cap_size: float
    log_uncertainty_limit: float
    x_limits: tuple[float, float] | None
    legend_location: LegendLocation | None
    legend_alpha: float
    occluder: tuple[float, float, float, float] | None
    occluder_alpha: float
    annotation_position: tuple[float, float]
    annotation: str | None
    draw_order: tuple[int, ...] | None = None
    legend_order: tuple[int, ...] | None = None


class Effects(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    blur: float
    noise: float
    noise_seed: str
    jpeg_quality: int | None


class SampleSpec(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Resolved settings that replay one chart without the generation config."""

    split: str
    index: int
    subset: str | None
    config_hash: str
    content: ContentSpec
    appearance: Appearance
    effects: Effects
    sample_step: float
    chart_type: Literal["line"] = "line"
    schema_version: Literal["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7"] = (
        BASE_SCHEMA_VERSION
    )
    semantics_version: str = SEMANTICS_VERSION
    font_asset: FontAsset | None = None

    def document(self) -> dict[str, object]:
        """Return the specification fields without an unused font reference."""
        fields: dict[str, object] = msgspec.to_builtins(self)
        if self.font_asset is None:
            del fields["font_asset"]
        return fields

    def encode(self) -> bytes:
        """Return deterministic MessagePack with finite floating-point values."""
        if self.schema_version == SPEC_SCHEMA_VERSION:
            return canonical_bytes(self)
        if self.font_asset is not None:
            raise ValueError("Custom font references require specification 1.6")
        legacy = msgspec.to_builtins(self)
        del legacy["font_asset"]
        if self.schema_version == BASE_SCHEMA_VERSION:
            return canonical_bytes(legacy)
        content = legacy["content"]
        del content["presentation"]
        if self.schema_version != "0.5":
            del legacy["appearance"]["draw_order"]
            del legacy["appearance"]["legend_order"]
        if self.schema_version not in ("0.4", "0.5"):
            del content["draw_trace"]
        if self.schema_version in ("0.1", "0.2"):
            for field in ("quality", "scene_case", "rejections"):
                del content[field]
            content["x_scale"].pop("power", None)
            content["y_scale"].pop("power", None)
            for curve in content["curves"]:
                del curve["noise"]
                del curve["uncertainty_upper"]
            if self.schema_version == "0.1":
                del content["reverse_x"]
                del content["reverse_y"]
        return canonical_bytes(legacy)

    @property
    def sample_id(self) -> str:
        """Return the digest of the canonical specification."""
        return hashlib.blake2b(
            self.encode(), digest_size=20, person=b"synth-plot-spec"
        ).hexdigest()


def canonical_bytes(value: object) -> bytes:
    """Encode a finite value with map keys in deterministic order."""

    def require_finite(item: object) -> None:
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("Sample specifications require finite floats")
        if isinstance(item, dict):
            for key, child in item.items():
                require_finite(key)
                require_finite(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                require_finite(child)

    built = (
        value.document()
        if isinstance(value, SampleSpec)
        else msgspec.to_builtins(value)
    )
    require_finite(built)
    return msgspec.msgpack.encode(built, order="deterministic")


def resolve(key: SampleKey, space: SplitSpace) -> SampleSpec:
    """Sample content, appearance, and effects through independent streams."""
    scene = sample_scene(key, space)
    content = ContentSpec(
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
    drawing = space.drawing
    quality = scene.quality
    defaults = SplitSpace()
    dpi = (
        float(key.rng("quality", "dpi").uniform(*quality.dpi))
        if quality is not None and drawing.dpi == defaults.drawing.dpi
        else drawing.dpi
    )
    blur_range = (
        quality.blur
        if quality is not None and space.blur == defaults.blur
        else space.blur
    )
    noise_range = (
        quality.noise
        if quality is not None and space.noise == defaults.noise
        else space.noise
    )
    jpeg_range = (
        quality.jpeg
        if quality is not None and space.jpeg_quality == defaults.jpeg_quality
        else space.jpeg_quality
    )
    theme = THEMES[scene.style]
    left = float(key.rng("layout", "left").uniform(*drawing.left_margin))
    bottom = float(key.rng("layout", "bottom").uniform(*drawing.bottom_margin))
    font_choice = int(key.rng("layout", "font").integers(len(drawing.fonts)))
    palette = drawing.palette or theme.palette
    strokes = []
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
    labels = drawing.labels[int(key.rng("labels").integers(len(drawing.labels)))]
    if scene.x_scale.kind == "date":
        labels = (labels[0], "Date", "1", labels[3], labels[4])
    appearance = Appearance(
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
        strokes=tuple(strokes),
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
    effects = Effects(
        float(key.rng("effects", "blur").uniform(*blur_range)),
        float(key.rng("effects", "noise").uniform(*noise_range)),
        key.entropy("effects", "noise-array"),
        None
        if jpeg_range is None
        else int(key.rng("effects", "jpeg").integers(jpeg_range[0], jpeg_range[1] + 1)),
    )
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
        digest(
            [
                settings,
                msgspec.to_builtins({name: THEMES[name] for name in space.styles}),
            ]
        ),
        content,
        appearance,
        effects,
        space.sample_step,
        schema_version=SPEC_SCHEMA_VERSION if font_asset else BASE_SCHEMA_VERSION,
        font_asset=font_asset,
    )


def resolve_sample(
    config: Config, *, split: str, index: int, subset: str | None = None
) -> SampleSpec:
    """Resolve a sample from the effective configuration and its root seed."""
    return config.generator(split=split, subset=subset).spec(index)


def make_sample(
    spec: SampleSpec,
    *,
    profile: Profile | None = None,
    font_assets: FontRegistry | None = None,
) -> Sample:
    """Build a chart and requested targets from a resolved specification."""
    from .complexity import difficulty
    from .fields import derive_targets, select_fields
    from .render import render

    if _SUPPORTED_VERSIONS.get(spec.schema_version) != spec.semantics_version:
        raise ValueError(
            f"Unsupported sample specification versions {spec.schema_version}/{spec.semantics_version}"
        )
    identifier = spec.sample_id
    content = spec.content
    scene = build_scene(
        spec.appearance.style,
        content.size,
        content.x_scale,
        content.y_scale,
        [curve.build() for curve in content.curves],
    )
    profile = profile or Profile()
    requested, dependencies = select_fields(profile, legacy=spec.semantics_version == "0.1")
    rendered = render(
        scene,
        spec,
        layers="ink" in dependencies,
        centerline="centerline" in requested,
        unclipped="unclipped" in requested,
        geometric="geometric_coverage" in requested,
        anatomy="anatomy" in requested,
        font_assets=font_assets,
    )
    instances, maps, metadata = derive_targets(
        scene, spec, rendered, profile, requested, dependencies
    )
    metadata.update(
        {
            "schema": ARCHIVE_SCHEMA,
            "spec_schema_version": spec.schema_version,
            "semantics_version": spec.semantics_version,
            "index": spec.index,
            "split": spec.split,
            "subset": spec.subset,
            "sample_id": identifier,
            "config_hash": spec.config_hash,
            "geometry": scene.geometry,
            "provenance": scene.provenance,
            "curve_provenance": [curve.provenance() for curve in scene.curves],
            "evidence": {
                "observable": ["image", "anatomy.text", "anatomy.legend"],
                "derived": [
                    "observations_image",
                    "path_image",
                    "coordinates",
                    "maps",
                    "landmarks",
                ],
                "ambiguous": ["ambiguous", "visible_multilabel", "occluded_coverage"],
                "privileged": [
                    "observations_data",
                    "path_data",
                    "expression",
                    "derivative",
                    "relationships",
                    "provenance",
                ],
            },
        }
    )
    if spec.semantics_version >= "0.3":
        metadata["difficulty"] = difficulty(spec)
        metadata["quality"] = content.quality
        if spec.schema_version in (BASE_SCHEMA_VERSION, SPEC_SCHEMA_VERSION):
            metadata["presentation"] = content.presentation
        metadata["scene_case"] = content.scene_case
        metadata["intentional_aliasing"] = content.scene_case == "aliased_peak"
        metadata["rejections"] = dict(content.rejections)
        if content.draw_trace:
            metadata["draw_trace"] = dict(content.draw_trace)
        if spec.subset is not None and "/" in spec.subset:
            from .split import get_subset, training_distance

            reservation = get_subset(spec.split, spec.subset)
            if spec.schema_version in (BASE_SCHEMA_VERSION, SPEC_SCHEMA_VERSION):
                reservation = reservation.for_index(spec.index)
            metadata.update(reservation.metadata())
            if spec.schema_version in (BASE_SCHEMA_VERSION, SPEC_SCHEMA_VERSION):
                metadata["ood_distance"] = training_distance(spec)
            else:
                metadata["ood_distance"] = float(len(reservation.axes)) * (
                    2 if reservation.severity == "far" else 1
                )
            annotations: list[JSON] = list(sorted(requested))
            trace: dict[str, JSON] = {
                "content": [curve.expression.name for curve in content.curves],
                "appearance": spec.appearance.style,
                "annotation": annotations,
            }
            trace.update(dict(content.draw_trace))
            metadata["draw_trace"] = trace
    return Sample(rendered.image, instances, maps, metadata, rendered.coordinates)
