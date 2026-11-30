"""Resolve and replay line charts through a versioned sample specification.

Use resolve_sample to create a replayable spec. Use make_sample to render it
with the selected profile and any required custom font.
"""

from __future__ import annotations

import hashlib
import tomllib
from typing import TYPE_CHECKING, Literal

import msgspec
import numpy as np

from .defaults import resource
from .font_assets import FontAsset, FontRegistry, identify_font
from .model import (
    DEFAULT_SPACE,
    JSON,
    AxisScale,
    LegendLocation,
    Presentation,
    Profile,
    Sample,
    SplitSpace,
    space_settings,
)
from .sampling import Scene, build_scene, sample_scene
from .sampling.curves import Curve
from .sampling.expressions import Expression
from .sampling.keys import SampleKey, digest
from .serialization import require_finite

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
    """Fallback colors, font, frame, and grid for a style preset.

    Attributes:
        background: Figure background color.
        panel: Plot panel background color.
        ink: Color used for labels and frame strokes.
        grid: Style preset grid color.
        palette: Series colors in paint order. Empty uses the style preset.
        font: Chosen font family name.
        frame: Draw the plot panel frame when true.
        grid_axis: Axes with visible grid lines, or none.
        grid_style: Matplotlib grid line pattern.
    """

    background: str
    panel: str
    ink: str
    grid: str
    palette: tuple[str, ...]
    font: str
    frame: bool
    grid_axis: Literal["both", "x", "y", "none"]
    grid_style: str


# Msgspec uses the class docstring as a published schema description.
# Resolved curve settings and observations stored for replay.
#
# Attributes:
#     expression: Latent expression tree for the curve.
#     sampling: Allowed or selected observation position modes.
#     x: X coordinates or the x axis transform.
#     amplitude: Scale applied to the normalized expression value.
#     offset: Resolved vertical shift in data units.
#     observed: Boolean flags for measurements that remain after dropout.
#     breaks: Intervals across which the path must remain disconnected.
#     gap: Optional missing interval on the normalized x axis.
#     uncertainty: Lower uncertainty size in data units.
#     errorbar: Draw uncertainty bars for this curve.
#     band: Draw an uncertainty band for this curve.
#     domain: Data x bounds used to normalize the observations.
#     noise: Channel noise standard deviation or its bounds in 8-bit levels.
#     uncertainty_upper: Upper uncertainty size when different from the lower
#         size.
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

    def __post_init__(self) -> None:
        """Validate observation and interval lengths before building arrays.

        Raises:
            ValueError: The curve has too few positions or mismatched arrays.
        """
        count = len(self.x)
        if count < 2:
            raise ValueError("A resolved curve requires at least two x positions")
        if len(self.observed) != count:
            raise ValueError(
                "A resolved curve requires one observed flag per x position"
            )
        if len(self.breaks) != count - 1:
            raise ValueError("A resolved curve requires one breaks flag per interval")
        if self.noise is not None and len(self.noise) != count:
            raise ValueError("A resolved curve requires one noise value per x position")

    def build(self) -> Curve:
        """Build the arrays required by the chart and targets.

        Returns:
            The reconstructed curve and observation arrays.
        """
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


# Msgspec uses the class docstring as a published schema description.
# Resolved series, scale settings, and chart presentation.
#
# Attributes:
#     size: Dimensions or indexed length in the units of the enclosing record.
#     x_scale: Scale for data on the x axis.
#     y_scale: Scale for data on the y axis.
#     curves: Curves in series index order.
#     reverse_x: Reverse the x data axis.
#     reverse_y: Reverse the y data axis.
#     quality: Weighted image-quality tiers or the selected tier.
#     scene_case: Generation preset for a specific scene condition.
#     rejections: Counts grouped by reason a sampling candidate was rejected.
#     draw_trace: Resolved selectors recorded for the sample.
#     presentation: Normal, sparkline, or vertical-time chart presentation.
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


# Msgspec uses the class docstring as a published schema description.
# Resolved series color, line, marker, and opacity settings.
#
# Attributes:
#     color: Color applied to the corresponding artist.
#     style: Chosen style preset or resolved line style.
#     marker: Marker glyph name, or None for no glyph.
#     marker_size: Marker size or marker size bounds in points.
#     width: Width in pixels or typographic points as specified by the record.
#     alpha: Opacity from zero to one.
#     antialias: Available antialias settings or the resolved setting.
class Stroke(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    color: str
    style: str
    marker: str
    marker_size: float
    width: float
    alpha: float
    antialias: bool


# Msgspec uses the class docstring as a published schema description.
# Resolved layout and artist settings for one chart.
#
# Attributes:
#     style: Chosen style preset or resolved line style.
#     dpi: Dots per inch for the chart or the bounds for that setting.
#     axes: Shift axes that define the evaluation condition.
#     background: Figure background color.
#     panel: Plot panel background color.
#     ink: Color of labels and foreground strokes.
#     frame: Draw the plot panel frame when true.
#     font: Chosen font family name.
#     font_size: Font size or font size bounds in typographic points.
#     labels: Title and axis quantities with units in display order.
#     grid_axis: Axes with visible grid lines, or none.
#     grid_color: Color of the rendered grid.
#     grid_style: Matplotlib grid line pattern.
#     grid_width: Width of grid lines in typographic points.
#     strokes: Resolved strokes in series index order.
#     band_alpha: Opacity of uncertainty bands.
#     errorbar_alpha: Opacity of error bars.
#     errorbar_width: Error bar stroke width in points.
#     errorbar_stride: Observation interval at which an error bar is drawn.
#     errorbar_cap_size: Error bar cap size in points.
#     log_uncertainty_limit: Largest relative uncertainty on the log scale.
#     x_limits: Resolved clipping limits for the x axis.
#     legend_location: Placement of the legend, or None when absent.
#     legend_alpha: Opacity of the legend background.
#     occluder: Resolved foreground rectangle, or None when absent.
#     occluder_alpha: Opacity of the foreground occluder.
#     annotation_position: Label position as fractions of the panel size.
#     annotation: Resolved foreground label, or None when absent.
#     draw_order: One-based instance IDs in paint order.
#     legend_order: One-based instance IDs in legend order.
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

    def axis_labels(self, *, vertical: bool) -> tuple[str, str, str, str, str]:
        """Return the axis quantities and units in their display order.

        Args:
            vertical: Use the vertical-time axis orientation when true.

        Returns:
            The axis quantities and units in their display order.
        """
        title, x_quantity, x_unit, y_quantity, y_unit = self.labels
        if vertical:
            return title, y_quantity, y_unit, x_quantity, x_unit
        return self.labels


# Msgspec uses the class docstring as a published schema description.
# Resolved blur, channel noise, and JPEG settings.
#
# Attributes:
#     blur: Gaussian blur radius or its bounds in pixels.
#     noise: Channel noise standard deviation or its bounds in 8-bit levels.
#     noise_seed: Stable hexadecimal seed used for independent channel noise.
#     jpeg_quality: JPEG encoder quality or its bounds. None skips
#         compression.
class Effects(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    blur: float
    noise: float
    noise_seed: str
    jpeg_quality: int | None


# Msgspec uses the class docstring as a published schema description.
# Attributes:
#     split: Name of the sample split.
#     index: Zero-based sample index within its split or reservation.
#     subset: Named evaluation reservation, if one is selected.
#     config_hash: Digest of the effective generation settings.
#     content: The observed curves, scales, and presentation of the chart.
#     appearance: Resolved layout and paint effects.
#     effects: Blur, channel noise, and JPEG encoding settings.
#     sample_step: Distance in pixels between target path samples.
#     chart_type: Discriminator for the resolved chart type.
#     schema_version: Version of the sample specification fields.
#     semantics_version: Version of rendering and target generation behavior.
#     font_asset: Identity of the custom font required for replay, if present.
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
        """Return the specification fields without an unused font reference.

        Returns:
            The specification fields without an unused font reference.
        """
        fields: dict[str, object] = msgspec.to_builtins(self)
        if self.font_asset is None:
            del fields["font_asset"]
        return fields

    def encode(self) -> bytes:
        """Return deterministic MessagePack with finite floating-point values.

        Returns:
            Deterministic MessagePack with finite floating-point values.

        Raises:
            ValueError: The schema or semantics version cannot be encoded.
        """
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
        """The digest of the canonical specification.

        Returns:
            The hexadecimal digest of the canonical specification.
        """
        return hashlib.blake2b(
            self.encode(), digest_size=20, person=b"synth-plot-spec"
        ).hexdigest()


def canonical_bytes(value: object) -> bytes:
    """Encode a finite value with map keys in deterministic order.

    Args:
        value: Spec, struct, or other MessagePack-compatible value.

    Returns:
        Canonical MessagePack bytes with sorted map keys.
    """
    built = (
        value.document()
        if isinstance(value, SampleSpec)
        else msgspec.to_builtins(value)
    )
    require_finite(built, "Sample specifications require finite floats")
    return msgspec.msgpack.encode(built, order="deterministic")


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


def resolve(key: SampleKey, space: SplitSpace) -> SampleSpec:
    """Sample content, appearance, and effects through independent streams.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        space: Sampling and drawing settings for the split.

    Returns:
        The canonical spec before rendering or target derivation.
    """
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


def make_sample(
    spec: SampleSpec,
    *,
    profile: Profile | None = None,
    font_assets: FontRegistry | None = None,
) -> Sample:
    """Build a chart and requested targets from a resolved specification.

    Args:
        spec: Resolved specification for one chart.
        profile: Controls which targets to compute and return.
        font_assets: Registry that maps custom font names to local TTF or OTF
            files.

    Returns:
        The RGB image and annotations selected by the profile.

    Raises:
        ValueError: The spec version or its resolved settings cannot be
            replayed.
    """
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
    _describe_sample(spec, scene, identifier, requested, metadata)
    return Sample(rendered.image, instances, maps, metadata, rendered.coordinates)


def _describe_sample(
    spec: SampleSpec,
    scene: Scene,
    identifier: str,
    requested: set[str],
    metadata: dict[str, JSON],
) -> None:
    """Attach the requested replay and chart metadata to the sample.

    Args:
        spec: Resolved specification for one chart.
        scene: Chart layout and sampled curves.
        identifier: Stable sample identifier derived from the encoded spec.
        requested: Names of the requested output fields.
        metadata: Metadata dictionary to update in place.
    """
    from .complexity import difficulty

    content = spec.content
    current_layout = spec.schema_version in (BASE_SCHEMA_VERSION, SPEC_SCHEMA_VERSION)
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
        if current_layout:
            metadata["presentation"] = content.presentation
        metadata["scene_case"] = content.scene_case
        metadata["intentional_aliasing"] = content.scene_case == "aliased_peak"
        metadata["rejections"] = dict(content.rejections)
        if content.draw_trace:
            metadata["draw_trace"] = dict(content.draw_trace)
        _describe_reservation(spec, requested, metadata, current_layout=current_layout)


def _describe_reservation(
    spec: SampleSpec,
    requested: set[str],
    metadata: dict[str, JSON],
    *,
    current_layout: bool,
) -> None:
    """Attach the frozen evaluation tags and reference distance when required.

    Args:
        spec: Resolved specification for one chart.
        requested: Names of the requested output fields.
        metadata: Metadata dictionary to update in place.
        current_layout: Whether the stored spec uses the current presentation
            fields.
    """
    content = spec.content
    if spec.subset is None or "/" not in spec.subset:
        return
    from .split.quotas import get_subset
    from .split.reference import training_distance

    reservation = get_subset(spec.split, spec.subset)
    if current_layout:
        reservation = reservation.for_index(spec.index)
    metadata.update(reservation.metadata())
    if current_layout:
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


THEMES = msgspec.convert(
    tomllib.loads(resource("configs/default/themes.toml").read_text(encoding="utf-8")),
    type=dict[str, Theme],
)
