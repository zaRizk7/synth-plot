"""Versioned sample specifications and canonical encoding."""

from __future__ import annotations

import hashlib
import tomllib
from typing import Literal

import numpy as np
from msgspec import Struct, convert, to_builtins
from msgspec.msgpack import encode as encode_msgpack

from ..config.defaults import resource
from ..config.fonts import FontAsset
from ..config.settings import LegendLocation, Presentation
from ..sample.coordinates import AxisScale
from ..sampling.curves import Curve
from ..sampling.expressions import Expression
from ..serialization import require_finite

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


class Theme(Struct, frozen=True):
    """Fallback colors, font, frame, and grid for a style preset.

    Attributes:
        background: Figure background color.
        panel: Plot panel background color.
        ink: Color used for labels and frame strokes.
        grid: Style preset grid color.
        palette: Default series colors in paint order.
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


class CurveSpec(Struct, frozen=True, forbid_unknown_fields=True):
    # The published sample schema has no class description for this record.
    # Resolved curve settings and observations stored for replay.
    #
    # Attributes:
    #     expression: Latent expression tree for the curve.
    #     sampling: Mode used to select observation positions.
    #     x: Observation positions in data units, in ascending order.
    #     amplitude: Scale applied to the normalized expression value.
    #     offset: Resolved vertical shift in data units.
    #     observed: Boolean flags for measurements that remain after dropout.
    #     breaks: Flags for disconnected intervals between adjacent positions.
    #     gap: Optional missing interval on the normalized x axis.
    #     uncertainty: Lower uncertainty size in data units.
    #     errorbar: Draw uncertainty bars for this curve.
    #     band: Draw an uncertainty band for this curve.
    #     domain: Data x bounds used to normalize the observations.
    #     noise: Y noise in data units for each position. None means no stored noise.
    #     uncertainty_upper: Upper uncertainty in data units. None uses uncertainty.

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


class ContentSpec(Struct, frozen=True, forbid_unknown_fields=True):
    # The published sample schema has no class description for this record.
    # Resolved series, scale settings, and chart presentation.
    #
    # Attributes:
    #     size: Image width and height in pixels.
    #     x_scale: Scale for data on the x axis.
    #     y_scale: Scale for data on the y axis.
    #     curves: Curves in series index order.
    #     reverse_x: Reverse the x data axis.
    #     reverse_y: Reverse the y data axis.
    #     quality: Selected image quality tier. None means no tier was selected.
    #     scene_case: Generation preset for a specific scene condition.
    #     rejections: Counts grouped by reason a sampling candidate was rejected.
    #     draw_trace: Resolved selectors recorded for the sample.
    #     presentation: Normal, sparkline, or vertical-time chart presentation.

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


class Stroke(Struct, frozen=True, forbid_unknown_fields=True):
    # The published sample schema has no class description for this record.
    # Resolved series color, line, marker, and opacity settings.
    #
    # Attributes:
    #     color: Color applied to the corresponding artist.
    #     style: Matplotlib line style.
    #     marker: Matplotlib marker name. The string "None" omits markers.
    #     marker_size: Marker size in points.
    #     width: Line width in points.
    #     alpha: Opacity from zero to one.
    #     antialias: Apply antialiasing to the line when true.

    color: str
    style: str
    marker: str
    marker_size: float
    width: float
    alpha: float
    antialias: bool


class Appearance(Struct, frozen=True, forbid_unknown_fields=True):
    # The published sample schema has no class description for this record.
    # Resolved layout and artist settings for one chart.
    #
    # Attributes:
    #     style: Chart style preset name.
    #     dpi: Image resolution in dots per inch.
    #     axes: Left, bottom, width, and height as fractions of the figure.
    #     background: Figure background color.
    #     panel: Plot panel background color.
    #     ink: Color of labels and foreground strokes.
    #     frame: Draw the plot panel frame when true.
    #     font: Chosen font family name.
    #     font_size: Font size in points.
    #     labels: Title, x quantity, x unit, y quantity, and y unit.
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
    #     occluder: Left, bottom, width, and height in panel fractions. None omits it.
    #     occluder_alpha: Opacity of the foreground occluder.
    #     annotation_position: Label position as fractions of the panel size.
    #     annotation: Resolved foreground label, or None when absent.
    #     draw_order: One-based instance IDs in paint order. None uses series order.
    #     legend_order: One-based instance IDs in legend order. None uses series order.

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


class Effects(Struct, frozen=True, forbid_unknown_fields=True):
    # The published sample schema has no class description for this record.
    # Resolved blur, channel noise, and JPEG settings.
    #
    # Attributes:
    #     blur: Gaussian blur radius in pixels.
    #     noise: Channel noise standard deviation in 8-bit levels.
    #     noise_seed: Stable hexadecimal seed used for independent channel noise.
    #     jpeg_quality: JPEG encoder quality from 1 to 100. None skips compression.

    blur: float
    noise: float
    noise_seed: str
    jpeg_quality: int | None


class SampleSpec(Struct, frozen=True, forbid_unknown_fields=True):
    """Resolved settings that replay one chart without the generation config."""

    # Keep the class docstring as published in the sample schema.
    # Attributes:
    #     split: Name of the sample split.
    #     index: Zero-based sample index within its split or reservation.
    #     subset: Named evaluation reservation, if one is selected.
    #     config_hash: Digest of the effective generation settings.
    #     content: The observed curves, scales, and presentation of the chart.
    #     appearance: Resolved layout and artist settings.
    #     effects: Blur, channel noise, and JPEG encoding settings.
    #     sample_step: Distance in pixels between target path samples.
    #     chart_type: Discriminator for the resolved chart type.
    #     schema_version: Version of the sample specification fields.
    #     semantics_version: Version of rendering and target generation behavior.
    #     font_asset: Identity of the custom font required for replay, if present.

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
        fields: dict[str, object] = to_builtins(self)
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
        legacy = to_builtins(self)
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
    built = value.document() if isinstance(value, SampleSpec) else to_builtins(value)
    require_finite(built, "Sample specifications require finite floats")
    return encode_msgpack(built, order="deterministic")


THEMES = convert(
    tomllib.loads(resource("configs/default/themes.toml").read_text(encoding="utf-8")),
    type=dict[str, Theme],
)
