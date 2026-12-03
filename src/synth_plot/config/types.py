"""Field types for generator settings and effective configuration."""

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

from msgspec import Meta

from ..utils.metadata import describe_field

type FontRegistry = Mapping[str, str | Path]
type _Name = Annotated[
    str,
    describe_field("Name under which the custom font is registered."),
]
type _Sha256 = Annotated[str, describe_field("Expected hexadecimal SHA-256 digest.")]
type Table = dict[str, object]
type CommonSpace[T] = Annotated[
    T,
    describe_field("Common sampling and drawing settings."),
]
type _Splits[T] = Annotated[
    dict[str, T],
    describe_field("Effective sampling spaces keyed by split name."),
]
type TargetProfile[T] = Annotated[
    T,
    describe_field("Annotation profile used to select generated targets."),
]
type _Quotas = Annotated[
    dict[str, int],
    describe_field("Explicit sample count overrides keyed by subset."),
]
type LegendLocation = Literal[
    "best",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "right",
    "center left",
    "center right",
    "lower center",
    "upper center",
    "center",
]
type SceneCase = Literal["random", "crossing", "overlap", "narrow_peak", "aliased_peak"]
type Presentation = Literal["standard", "sparkline", "vertical_time"]
type SharedObservationGrid = Annotated[
    bool, Meta(description="Use one x grid for every series.")
]
type ObservationNoiseStd = Annotated[
    float, Meta(ge=0, description="Measurement noise in y data units.")
]
type ObservationHeteroscedasticity = Annotated[
    float,
    Meta(ge=0, description="Noise scale increase with normalized response."),
]
type ObservationDropoutBias = Annotated[
    float,
    Meta(ge=0, le=1, description="Dropout increase with normalized response."),
]
type ObservationOutlierRate = Annotated[
    float,
    Meta(ge=0, le=1, description="Probability of a measurement outlier."),
]
type ObservationOutlierScale = Annotated[
    float, Meta(ge=0, description="Outlier scale in y data units.")
]
type ObservationUncertaintyAsymmetry = Annotated[
    float, Meta(gt=0, description="Upper-to-lower uncertainty ratio.")
]
type _Probability = Annotated[
    float,
    describe_field("Relative selection weight within one conditional group."),
]
type _ChoiceWhen = Annotated[
    tuple[tuple[str, str], ...],
    describe_field("Selector values required before this rule applies."),
]
type _Values = Annotated[
    tuple[tuple[str, str], ...],
    describe_field("Selector assignments made when this rule is chosen."),
]
type _DrawName = Annotated[
    str,
    describe_field("Selector name available to later draws."),
]
type _Kind = Annotated[
    Literal[
        "uniform",
        "log_uniform",
        "normal",
        "truncated_normal",
        "beta",
        "mixture",
        "grammar",
    ],
    describe_field("Distribution or categorical selection rule."),
]
type _Arguments = Annotated[
    tuple[float | str, ...],
    describe_field("Distribution parameters or names of preceding selectors."),
]
type _Options = Annotated[
    tuple[str, ...],
    describe_field("Allowed categorical output strings."),
]
type _DrawWhen = Annotated[
    dict[str, str],
    describe_field("Selector values required before this rule applies."),
]
type _HoldoutFamilies = Annotated[
    tuple[str, ...],
    describe_field("Allowed or matched leaf family names."),
]
type _HoldoutOperators = Annotated[
    tuple[str, ...],
    describe_field("Allowed or matched composition operator names."),
]
type _HoldoutStyles = Annotated[
    tuple[str, ...],
    describe_field("Allowed or matched plot style names."),
]
type _HoldoutSampling = Annotated[
    tuple[str, ...],
    describe_field("Allowed or selected observation position modes."),
]
type _Complexity = Annotated[
    tuple[int, int] | None,
    describe_field("Complexity constraint or measured value for this record."),
]
type _HoldoutParameters = Annotated[
    tuple[tuple[str, int, float, float], ...],
    describe_field("Parameter predicates as (family, index, minimum, maximum) tuples."),
]
type _Compositions = Annotated[
    tuple[str, ...],
    describe_field("Canonical expression structures that the holdout matches."),
]
type _DrawingDpi = Annotated[
    float,
    describe_field("Dots per inch for the chart or the bounds for that setting."),
]
type _LeftMargin = Annotated[
    tuple[float, float],
    describe_field("Range for the left panel margin as a fraction of width."),
]
type _BottomMargin = Annotated[
    tuple[float, float],
    describe_field("Range for the bottom panel margin as a fraction of height."),
]
type _RightEdge = Annotated[
    float,
    describe_field("Right panel edge as a fraction of width."),
]
type _TopEdge = Annotated[
    float,
    describe_field("Top panel edge as a fraction of height."),
]
type _Fonts = Annotated[
    tuple[str, ...],
    describe_field("Font choices. An empty name uses the style preset."),
]
type _FontSize = Annotated[
    tuple[float, float],
    describe_field("Font size or font size bounds in typographic points."),
]
type _Labels = Annotated[
    tuple[tuple[str, str, str, str, str], ...],
    describe_field("Title and axis quantities with units in display order."),
]
type _GridRate = Annotated[float, describe_field("Probability of drawing grid lines.")]
type _GridWidth = Annotated[
    float,
    describe_field("Width of grid lines in typographic points."),
]
type _Palette = Annotated[
    tuple[str, ...],
    describe_field("Series colors in paint order. Empty uses the style preset."),
]
type _LineStyles = Annotated[
    tuple[str, ...],
    describe_field("Allowed stroke pattern strings."),
]
type _Markers = Annotated[tuple[str, ...], describe_field("Allowed marker names.")]
type _MarkerSize = Annotated[
    tuple[float, float],
    describe_field("Marker size or marker size bounds in points."),
]
type _LineWidth = Annotated[
    tuple[float, float],
    describe_field("Line width or line width bounds in points."),
]
type _LineAlpha = Annotated[
    tuple[float, ...],
    describe_field("Available line opacity values from zero to one."),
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
type _ClipLeft = Annotated[
    tuple[float, float],
    describe_field("Left clipping fraction or its bounds."),
]
type _ClipRight = Annotated[
    tuple[float, float],
    describe_field("Right clipping fraction or its bounds."),
]
type _LegendRate = Annotated[float, describe_field("Probability of drawing a legend.")]
type _LegendLocations = Annotated[
    tuple[LegendLocation, ...],
    describe_field("Allowed legend placement names."),
]
type _LegendAlpha = Annotated[
    float,
    describe_field("Opacity of the legend background."),
]
type _OccluderX = Annotated[
    tuple[float, float],
    describe_field("Horizontal position or its bounds as a fraction of the panel."),
]
type _OccluderY = Annotated[
    tuple[float, float],
    describe_field("Vertical position or its bounds as a fraction of the panel."),
]
type _OccluderWidth = Annotated[
    tuple[float, float],
    describe_field("Occluder width or its bounds as a fraction of the panel."),
]
type _OccluderHeight = Annotated[
    tuple[float, float],
    describe_field("Occluder height or its bounds as a fraction of the panel."),
]
type _OccluderAlpha = Annotated[
    float,
    describe_field("Opacity of the foreground occluder."),
]
type _AnnotationRate = Annotated[
    float,
    describe_field("Probability of drawing a label in the panel."),
]
type _AnnotationPosition = Annotated[
    tuple[float, float],
    describe_field("Label position as fractions of the panel size."),
]
type _AnnotationText = Annotated[str, describe_field("Text of the foreground label.")]
type _FontFiles = Annotated[
    dict[str, str],
    describe_field("Local font paths keyed by custom family name."),
]
type _QualityTierName = Annotated[
    Literal["low", "medium", "high"],
    describe_field("Name used to identify the record."),
]
type _Weight = Annotated[
    float,
    describe_field("Relative weight for choosing the quality tier."),
]
type _LongSide = Annotated[
    tuple[int, int],
    describe_field("Inclusive size bounds for the longest image edge in pixels."),
]
type _QualityTierDpi = Annotated[
    tuple[float, float],
    describe_field("Dots per inch for the chart or the bounds for that setting."),
]
type _Jpeg = Annotated[
    tuple[int, int],
    describe_field("JPEG quality bounds from 1 to 100."),
]
type _QualityTierBlur = Annotated[
    tuple[float, float],
    describe_field("Gaussian blur radius or its bounds in pixels."),
]
type _QualityTierNoise = Annotated[
    tuple[float, float],
    describe_field("Channel noise standard deviation or its bounds in 8-bit levels."),
]
type _SamplingDistributionsParameters = Annotated[
    dict[str, dict[str, tuple[float, float]]],
    describe_field("Uniform bounds keyed by leaf family and parameter name."),
]
type _Amplitude = Annotated[
    tuple[float, float],
    describe_field("Uniform range for the latent response multiplier."),
]
type _Offset = Annotated[
    tuple[float, float],
    describe_field("Mean and standard deviation of the normal data offset."),
]
type _Uncertainty = Annotated[
    tuple[float, float],
    describe_field("Uniform bounds for observation uncertainty in data units."),
]
type _GapStart = Annotated[
    tuple[float, float],
    describe_field("Uniform bounds for the gap start on the normalized x axis."),
]
type _GapLength = Annotated[
    tuple[float, float],
    describe_field("Uniform bounds for the gap length on the normalized x axis."),
]
type _Jitter = Annotated[
    tuple[float, float],
    describe_field("Bounds for jitter as fractions of regular observation spacing."),
]
type _ClusterCenters = Annotated[
    tuple[float, float],
    describe_field("Uniform bounds for center positions on the normalized x axis."),
]
type _ClusterCount = Annotated[
    int,
    describe_field("Number of cluster centers to draw for one grid."),
]
type _ClusterStd = Annotated[
    float,
    describe_field("Standard deviation of the spread about a cluster center."),
]
type _AdaptiveBaseline = Annotated[
    float,
    describe_field("Minimum weight added to each adaptive interval."),
]
type _Instances = Annotated[
    tuple[int, int],
    describe_field("Inclusive bounds on the number of curves in one chart."),
]
type _Observations = Annotated[
    tuple[int, int],
    describe_field("Inclusive bounds on the number of observations per curve."),
]
type _Depth = Annotated[
    tuple[int, int],
    describe_field("Inclusive bounds on recursion depth."),
]
type _Sizes = Annotated[
    tuple[tuple[int, int], ...],
    describe_field("Allowed image sizes as (width, height) pairs in pixels."),
]
type _XScales[T] = Annotated[
    tuple[T, ...],
    describe_field("Supported x-axis transforms for this sampling space."),
]
type _YScales[T] = Annotated[
    tuple[T, ...],
    describe_field("Supported y-axis transforms for this sampling space."),
]
type _Choices[T] = Annotated[
    tuple[T, ...],
    describe_field("Conditional groups of weighted categorical assignments."),
]
type _Draws[T] = Annotated[
    tuple[T, ...],
    describe_field("Named draws that can refer to preceding selector values."),
]
type _Exclude[T] = Annotated[
    tuple[T, ...],
    describe_field("Holdout rules that reject a matching scene."),
]
type _Require[T] = Annotated[
    tuple[T, ...],
    describe_field("Holdout rules that an accepted scene must match."),
]
type _Attempts = Annotated[int, describe_field("Maximum number of candidate draws.")]
type _Provenance = Annotated[
    tuple[int, int, int] | None,
    describe_field("Expression digest or constraints on its allowed hash buckets."),
]
type _ProvenanceSalt = Annotated[
    str,
    describe_field("Salt that identifies the provenance reservation namespace."),
]
type _MissingRate = Annotated[
    float,
    describe_field("Probability of an observation dropout or a sampling gap."),
]
type _OverlapRate = Annotated[
    float,
    describe_field("Probability of reusing a prior curve for overlap."),
]
type _OcclusionRate = Annotated[
    float,
    describe_field("Probability of drawing a foreground occluder."),
]
type _ErrorbarRate = Annotated[
    float,
    describe_field("Probability of drawing error bars on a curve."),
]
type _BandRate = Annotated[
    float,
    describe_field("Probability of drawing an uncertainty band on a curve."),
]
type _ClipRate = Annotated[
    float,
    describe_field("Probability of restricting the x-axis limits."),
]
type _JpegQuality = Annotated[
    tuple[int, int] | None,
    describe_field("JPEG encoder quality or its bounds. None skips compression."),
]
type _Antialias = Annotated[
    tuple[bool, ...],
    describe_field("Available antialias settings or the resolved setting."),
]
type _ObservationDomain = Annotated[
    tuple[float, float],
    describe_field("Increasing x data bounds used to normalize the expression."),
]
type _Drawing[T] = Annotated[
    T,
    describe_field("Settings for drawing and styling the chart."),
]
type _ReverseX = Annotated[bool, describe_field("Reverse the x data axis.")]
type _ReverseY = Annotated[bool, describe_field("Reverse the y data axis.")]
type _NodeBudget = Annotated[
    int,
    describe_field("Maximum number of nodes in one expression tree."),
]
type _SceneCase = Annotated[
    SceneCase,
    describe_field("Generation preset for a specific scene condition."),
]
type _Presentation = Annotated[
    Presentation,
    describe_field("Normal, sparkline, or vertical-time chart presentation."),
]
type _Quality[T] = Annotated[
    tuple[T, ...],
    describe_field("Weighted image-quality tiers or the selected tier."),
]
type _AspectRatios = Annotated[
    tuple[tuple[int, int], ...],
    describe_field("Allowed width-to-height ratios as integer pairs."),
]
type _Observation[T] = Annotated[
    T,
    describe_field("Measurement noise, dropout, and shared-grid settings."),
]
type _Distributions[T] = Annotated[
    T,
    describe_field("Parameter bounds and related curve and observation settings."),
]

type _DatasetCount = Annotated[
    int, describe_field("Total number of indices in the finite dataset.")
]
type _DatasetQuotas[T] = Annotated[
    tuple[T, ...], describe_field("Exact quotas in dependency order.")
]
type _DatasetSnapshot = Annotated[
    bytes | None, describe_field("Canonical settings snapshot for finite generation.")
]
type _QuotaName = Annotated[str, describe_field("Attribute name and shuffle stream.")]
type _QuotaWeights = Annotated[
    dict[str, int], describe_field("Positive allocation weights by label.")
]
type _LabelConditions = Annotated[
    dict[str, tuple[str, ...]], describe_field("Allowed labels by attribute name.")
]
type _QuotaFraction = Annotated[
    float | None,
    describe_field("Share of the basis population or None for full allocation."),
]
type _PresetWeight = Annotated[int, describe_field("Positive preset draw weight.")]
type _PresetSpace = Annotated[Table, describe_field("Overlay for the selected space.")]
type _DatasetPresets[T] = Annotated[
    dict[str, T], describe_field("Weighted space presets keyed by label.")
]
type _AppearanceRules[T] = Annotated[
    tuple[T, ...], describe_field("Appearance overrides in increasing priority.")
]
type _SharedWidth = Annotated[
    tuple[float, float] | None, describe_field("Shared stroke width bounds in points.")
]
type _SharedAlpha = Annotated[
    tuple[float, float] | None, describe_field("Shared opacity bounds.")
]
type _DatasetBlur = Annotated[
    tuple[float, float] | None, describe_field("Blur radius bounds in image pixels.")
]
type _StyleWeights = Annotated[
    dict[str, int] | None, describe_field("Positive draw weights by stroke style.")
]
type _MarkerProbability = Annotated[
    float | None, describe_field("Probability in the closed interval zero to one.")
]
type _OptionalPaintOptions = Annotated[
    tuple[str, ...] | None,
    describe_field("Allowed options. None keeps inherited values."),
]
type _Distinct = Annotated[
    bool | None, describe_field("Select without replacement when true.")
]
