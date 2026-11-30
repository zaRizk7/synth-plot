"""Versioned sample specifications and canonical encoding."""

from __future__ import annotations

import hashlib
import tomllib
from typing import Literal

import numpy as np
from msgspec import Struct, convert, to_builtins
from msgspec.msgpack import encode as encode_msgpack

from ..config.fonts import FontAsset
from ..sample.coordinates import AxisScale
from ..sample.types import (
    ConfigHash,
    SampleIndex,
    SampleStep,
    SplitName,
    SubsetName,
)
from ..sampling.curves import Curve
from ..sampling.expressions import Expression
from ..sampling.types import LatentExpression
from ..utils.resources import resource
from ..utils.serialization import require_finite
from . import types as field_types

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
    """Fallback colors, font, frame, and grid for a style preset."""

    background: field_types._ThemeBackground
    panel: field_types._ThemePanel
    ink: field_types._ThemeInk
    grid: field_types._Grid
    palette: field_types._Palette
    font: field_types._ThemeFont
    frame: field_types._ThemeFrame
    grid_axis: field_types._ThemeGridAxis
    grid_style: field_types._ThemeGridStyle


class CurveSpec(Struct, frozen=True, forbid_unknown_fields=True):
    # Resolved curve settings and observations stored for replay.
    # Keep the published schema free of a class description.

    expression: LatentExpression[Expression]
    sampling: field_types._Sampling
    x: field_types._X
    amplitude: field_types._Amplitude
    offset: field_types._Offset
    observed: field_types._Observed
    breaks: field_types._Breaks
    gap: field_types._Gap
    uncertainty: field_types._Uncertainty
    errorbar: field_types._Errorbar
    band: field_types._Band
    domain: field_types._Domain
    noise: field_types._CurveSpecNoise = None
    uncertainty_upper: field_types._UncertaintyUpper = None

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
    # Resolved series, scale settings, and chart presentation.
    # Keep the published schema free of a class description.

    size: field_types._Size
    x_scale: field_types._XScale[AxisScale]
    y_scale: field_types._YScale[AxisScale]
    curves: field_types._Curves[CurveSpec]
    reverse_x: field_types._ReverseX = False
    reverse_y: field_types._ReverseY = False
    quality: field_types._Quality = None
    scene_case: field_types._SceneCase = "random"
    rejections: field_types._Rejections = ()
    draw_trace: field_types._DrawTrace = ()
    presentation: field_types._Presentation = "standard"


class Stroke(Struct, frozen=True, forbid_unknown_fields=True):
    # Resolved series color, line, marker, and opacity settings.
    # Keep the published schema free of a class description.

    color: field_types._Color
    style: field_types._StrokeStyle
    marker: field_types._Marker
    marker_size: field_types._MarkerSize
    width: field_types._Width
    alpha: field_types._Alpha
    antialias: field_types._Antialias


class Appearance(Struct, frozen=True, forbid_unknown_fields=True):
    # Resolved layout and artist settings for one chart.
    # Keep the published schema free of a class description.

    style: field_types._AppearanceStyle
    dpi: field_types._Dpi
    axes: field_types._Axes
    background: field_types._ThemeBackground
    panel: field_types._ThemePanel
    ink: field_types._AppearanceInk
    frame: field_types._ThemeFrame
    font: field_types._ThemeFont
    font_size: field_types._FontSize
    labels: field_types._Labels
    grid_axis: field_types._ThemeGridAxis
    grid_color: field_types._GridColor
    grid_style: field_types._ThemeGridStyle
    grid_width: field_types._GridWidth
    strokes: field_types._Strokes[Stroke]
    band_alpha: field_types._BandAlpha
    errorbar_alpha: field_types._ErrorbarAlpha
    errorbar_width: field_types._ErrorbarWidth
    errorbar_stride: field_types._ErrorbarStride
    errorbar_cap_size: field_types._ErrorbarCapSize
    log_uncertainty_limit: field_types._LogUncertaintyLimit
    x_limits: field_types._XLimits
    legend_location: field_types._LegendLocation
    legend_alpha: field_types._LegendAlpha
    occluder: field_types._Occluder
    occluder_alpha: field_types._OccluderAlpha
    annotation_position: field_types._AnnotationPosition
    annotation: field_types._Annotation
    draw_order: field_types._DrawOrder = None
    legend_order: field_types._LegendOrder = None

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
    # Resolved blur, channel noise, and JPEG settings.
    # Keep the published schema free of a class description.

    blur: field_types._Blur
    noise: field_types._EffectsNoise
    noise_seed: field_types._NoiseSeed
    jpeg_quality: field_types._JpegQuality


class SampleSpec(Struct, frozen=True, forbid_unknown_fields=True):
    """Resolved settings that replay one chart without the generation config."""

    split: SplitName
    index: SampleIndex
    subset: SubsetName
    config_hash: ConfigHash
    content: field_types._Content[ContentSpec]
    appearance: field_types._Appearance[Appearance]
    effects: field_types._Effects[Effects]
    sample_step: SampleStep
    chart_type: field_types._ChartType = "line"
    schema_version: field_types._SchemaVersion = BASE_SCHEMA_VERSION
    semantics_version: field_types._SemanticsVersion = SEMANTICS_VERSION
    font_asset: field_types._FontAsset[FontAsset] = None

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
