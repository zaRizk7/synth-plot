"""Field types for resolved sample specifications."""

from typing import Annotated, Literal

from ..config.types import LegendLocation, Presentation
from ..utils.metadata import describe_field

type _ThemeBackground = Annotated[str, describe_field("Figure background color.")]
type _ThemePanel = Annotated[str, describe_field("Plot panel background color.")]
type _ThemeInk = Annotated[
    str,
    describe_field("Color used for labels and frame strokes."),
]
type _Grid = Annotated[str, describe_field("Style preset grid color.")]
type _Palette = Annotated[
    tuple[str, ...],
    describe_field("Default series colors in paint order."),
]
type _ThemeFont = Annotated[str, describe_field("Chosen font family name.")]
type _ThemeFrame = Annotated[
    bool,
    describe_field("Draw the plot panel frame when true."),
]
type _ThemeGridAxis = Annotated[
    Literal["both", "x", "y", "none"],
    describe_field("Axes with visible grid lines, or none."),
]
type _ThemeGridStyle = Annotated[str, describe_field("Matplotlib grid line pattern.")]
type _Sampling = Annotated[
    str,
    describe_field("Mode used to select observation positions."),
]
type _X = Annotated[
    tuple[float, ...],
    describe_field("Observation positions in data units, in ascending order."),
]
type _Amplitude = Annotated[
    float,
    describe_field("Scale applied to the normalized expression value."),
]
type _Offset = Annotated[
    float,
    describe_field("Resolved vertical shift in data units."),
]
type _Observed = Annotated[
    tuple[bool, ...],
    describe_field("Boolean flags for measurements that remain after dropout."),
]
type _Breaks = Annotated[
    tuple[bool, ...],
    describe_field("Flags for disconnected intervals between adjacent positions."),
]
type _Gap = Annotated[
    tuple[float, float] | None,
    describe_field("Optional missing interval on the normalized x axis."),
]
type _Uncertainty = Annotated[
    float,
    describe_field("Lower uncertainty size in data units."),
]
type _Errorbar = Annotated[
    bool,
    describe_field("Draw uncertainty bars for this curve."),
]
type _Band = Annotated[bool, describe_field("Draw an uncertainty band for this curve.")]
type _Domain = Annotated[
    tuple[float, float],
    describe_field("Data x bounds used to normalize the observations."),
]
type _CurveSpecNoise = Annotated[
    tuple[float, ...] | None,
    describe_field(
        "Y noise in data units for each position. None means no stored noise."
    ),
]
type _UncertaintyUpper = Annotated[
    float | None,
    describe_field("Upper uncertainty in data units. None uses uncertainty."),
]
type _Size = Annotated[
    tuple[int, int],
    describe_field("Image width and height in pixels."),
]
type _XScale[T] = Annotated[T, describe_field("Scale for data on the x axis.")]
type _YScale[T] = Annotated[T, describe_field("Scale for data on the y axis.")]
type _Curves[T] = Annotated[
    tuple[T, ...],
    describe_field("Curves in series index order."),
]
type _ReverseX = Annotated[bool, describe_field("Reverse the x data axis.")]
type _ReverseY = Annotated[bool, describe_field("Reverse the y data axis.")]
type _Quality = Annotated[
    Literal["low", "medium", "high"] | None,
    describe_field("Selected image quality tier. None means no tier was selected."),
]
type _SceneCase = Annotated[
    str,
    describe_field("Generation preset for a specific scene condition."),
]
type _Rejections = Annotated[
    tuple[tuple[str, int], ...],
    describe_field("Counts grouped by reason a sampling candidate was rejected."),
]
type _DrawTrace = Annotated[
    tuple[tuple[str, str], ...],
    describe_field("Resolved selectors recorded for the sample."),
]
type _Presentation = Annotated[
    Presentation,
    describe_field("Normal, sparkline, or vertical-time chart presentation."),
]
type _Color = Annotated[
    str,
    describe_field("Color applied to the corresponding artist."),
]
type _StrokeStyle = Annotated[str, describe_field("Matplotlib line style.")]
type _Marker = Annotated[
    str,
    describe_field('Matplotlib marker name. The string "None" omits markers.'),
]
type _MarkerSize = Annotated[float, describe_field("Marker size in points.")]
type _Width = Annotated[float, describe_field("Line width in points.")]
type _Alpha = Annotated[float, describe_field("Opacity from zero to one.")]
type _Antialias = Annotated[
    bool,
    describe_field("Apply antialiasing to the line when true."),
]
type _AppearanceStyle = Annotated[str, describe_field("Chart style preset name.")]
type _Dpi = Annotated[float, describe_field("Image resolution in dots per inch.")]
type _Axes = Annotated[
    tuple[float, float, float, float],
    describe_field("Left, bottom, width, and height as fractions of the figure."),
]
type _AppearanceInk = Annotated[
    str,
    describe_field("Color of labels and foreground strokes."),
]
type _FontSize = Annotated[float, describe_field("Font size in points.")]
type _Labels = Annotated[
    tuple[str, str, str, str, str],
    describe_field("Title, x quantity, x unit, y quantity, and y unit."),
]
type _GridColor = Annotated[str, describe_field("Color of the rendered grid.")]
type _GridWidth = Annotated[
    float,
    describe_field("Width of grid lines in typographic points."),
]
type _Strokes[T] = Annotated[
    tuple[T, ...],
    describe_field("Resolved strokes in series index order."),
]
type _BandAlpha = Annotated[float, describe_field("Opacity of uncertainty bands.")]
type _ErrorbarAlpha = Annotated[float, describe_field("Opacity of error bars.")]
type _ErrorbarWidth = Annotated[
    float,
    describe_field("Error bar stroke width in points."),
]
type _ErrorbarStride = Annotated[
    int,
    describe_field("Observation interval at which an error bar is drawn."),
]
type _ErrorbarCapSize = Annotated[
    float,
    describe_field("Error bar cap size in points."),
]
type _LogUncertaintyLimit = Annotated[
    float,
    describe_field("Largest relative uncertainty on the log scale."),
]
type _XLimits = Annotated[
    tuple[float, float] | None,
    describe_field("Resolved clipping limits for the x axis."),
]
type _LegendLocation = Annotated[
    LegendLocation | None,
    describe_field("Placement of the legend, or None when absent."),
]
type _LegendAlpha = Annotated[
    float,
    describe_field("Opacity of the legend background."),
]
type _Occluder = Annotated[
    tuple[float, float, float, float] | None,
    describe_field(
        "Left, bottom, width, and height in panel fractions. None omits it."
    ),
]
type _OccluderAlpha = Annotated[
    float,
    describe_field("Opacity of the foreground occluder."),
]
type _AnnotationPosition = Annotated[
    tuple[float, float],
    describe_field("Label position as fractions of the panel size."),
]
type _Annotation = Annotated[
    str | None,
    describe_field("Resolved foreground label, or None when absent."),
]
type _DrawOrder = Annotated[
    tuple[int, ...] | None,
    describe_field("One-based instance IDs in paint order. None uses series order."),
]
type _LegendOrder = Annotated[
    tuple[int, ...] | None,
    describe_field("One-based instance IDs in legend order. None uses series order."),
]
type _Blur = Annotated[float, describe_field("Gaussian blur radius in pixels.")]
type _EffectsNoise = Annotated[
    float,
    describe_field("Channel noise standard deviation in 8-bit levels."),
]
type _NoiseSeed = Annotated[
    str,
    describe_field("Stable hexadecimal seed used for independent channel noise."),
]
type _JpegQuality = Annotated[
    int | None,
    describe_field("JPEG encoder quality from 1 to 100. None skips compression."),
]
type _Content[T] = Annotated[
    T,
    describe_field("The observed curves, scales, and presentation of the chart."),
]
type _Appearance[T] = Annotated[
    T,
    describe_field("Resolved layout and artist settings."),
]
type _Effects[T] = Annotated[
    T,
    describe_field("Blur, channel noise, and JPEG encoding settings."),
]
type _ChartType = Annotated[
    Literal["line"],
    describe_field("Discriminator for the resolved chart type."),
]
type _SpecFormat = Annotated[
    Literal["synth-plot/sample"],
    describe_field("Identifies the current sample specification layout."),
]
type _SchemaVersion = Annotated[
    Literal["0.8", "0.9"],
    describe_field("Version of the sample specification fields."),
]
type _SemanticsVersion = Annotated[
    Literal["0.6"],
    describe_field("Version of rendering and target generation behavior."),
]
type _FontAsset[T] = Annotated[
    T | None,
    describe_field("Identity of the custom font required for replay, if present."),
]
