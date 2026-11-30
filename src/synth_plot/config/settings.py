"""Generation settings, packaged defaults, and validation rules."""

from __future__ import annotations

from math import isfinite, log
from sys import float_info
from typing import Annotated, Any, Literal, cast

import numpy as np
from msgspec import Meta, Struct, field, to_builtins
from msgspec.structs import asdict, astuple

from ..sample.coordinates import AxisScale
from .defaults import generation_default
from .fonts import DEFAULT_FONTS

EXPRESSION_DERIVATIVE_STEP = 1e-5
EXPRESSION_PARAMETERS = {
    "linear": ("slope_factor",),
    "quadratic": ("amplitude", "center"),
    "exponential": ("rate",),
    "sigmoid": ("slope_factor", "center"),
    "spectral": ("frequency", "phase"),
    "step": ("threshold",),
    "peak": ("width_factor", "center"),
    "stochastic": (
        "phase_1",
        "phase_2",
        "phase_3",
        "phase_4",
        "phase_5",
        "phase_6",
        "phase_7",
        "phase_8",
    ),
    "chaotic": ("rate", "initial_state"),
    "damped": ("frequency", "decay"),
    "sawtooth": ("frequency",),
    "reciprocal": ("pole",),
    "growth": ("rate", "midpoint"),
}
FAMILIES = tuple(EXPRESSION_PARAMETERS)
OPERATORS = ("sum", "product", "compose")
SAMPLING = ("regular", "irregular", "clustered", "adaptive", "jittered", "log")
STYLES = (
    "matplotlib",
    "seaborn",
    "ggplot2",
    "base-r",
    "matlab",
    "plotly",
    "altair",
    "bokeh",
    "dark",
)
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


class Choice(Struct, frozen=True):
    """A weighted conditional or joint sampling choice.

    Attributes:
        probability: Relative selection weight within one conditional group.
        when: Selector values required before this rule applies.
        values: Selector assignments made when this rule is chosen.
    """

    probability: float = 1.0
    when: tuple[tuple[str, str], ...] = ()
    values: tuple[tuple[str, str], ...] = ()


class Draw(Struct, frozen=True):
    """A named categorical or numeric draw with optional dependencies.

    Attributes:
        name: Selector name available to later draws.
        kind: Distribution or categorical selection rule.
        arguments: Distribution parameters or names of preceding selectors.
        options: Allowed categorical output strings.
        when: Selector values required before this rule applies.
    """

    name: str
    kind: Literal[
        "uniform",
        "log_uniform",
        "normal",
        "truncated_normal",
        "beta",
        "mixture",
        "grammar",
    ]
    arguments: tuple[float | str, ...] = ()
    options: tuple[str, ...] = ()
    when: dict[str, str] = field(default_factory=dict)


class Holdout(Struct, frozen=True):
    """Exclude or require scenes that match every specified criterion.

    Attributes:
        families: Allowed or matched leaf family names.
        operators: Allowed or matched composition operator names.
        styles: Allowed or matched plot style names.
        sampling: Allowed or selected observation position modes.
        complexity: Complexity constraint or measured value for this record.
        parameters: Parameter predicates as (family, index, minimum, maximum)
            tuples.
        compositions: Canonical expression structures that the holdout matches.
    """

    families: tuple[str, ...] = ()
    operators: tuple[str, ...] = ()
    styles: tuple[str, ...] = ()
    sampling: tuple[str, ...] = ()
    complexity: tuple[int, int] | None = None
    parameters: tuple[tuple[str, int, float, float], ...] = ()
    compositions: tuple[str, ...] = ()


class Drawing(Struct, frozen=True):
    """Settings for chart layout and paint. Widths and sizes use points.

    Attributes:
        dpi: Dots per inch for the chart or the bounds for that setting.
        left_margin: Range for the left panel margin as a fraction of width.
        bottom_margin: Range for the bottom panel margin as a fraction of
            height.
        right_edge: Right panel edge as a fraction of width.
        top_edge: Top panel edge as a fraction of height.
        fonts: Font choices. An empty name uses the style preset.
        font_size: Font size or font size bounds in typographic points.
        labels: Title and axis quantities with units in display order.
        grid_rate: Probability of drawing grid lines.
        grid_width: Width of grid lines in typographic points.
        palette: Series colors in paint order. Empty uses the style preset.
        line_styles: Allowed stroke pattern strings.
        markers: Allowed marker names.
        marker_size: Marker size or marker size bounds in points.
        line_width: Line width or line width bounds in points.
        line_alpha: Available line opacity values from zero to one.
        band_alpha: Opacity of uncertainty bands.
        errorbar_alpha: Opacity of error bars.
        errorbar_width: Error bar stroke width in points.
        errorbar_stride: Observation interval at which an error bar is drawn.
        errorbar_cap_size: Error bar cap size in points.
        log_uncertainty_limit: Largest relative uncertainty on the log scale.
        clip_left: Left clipping fraction or its bounds.
        clip_right: Right clipping fraction or its bounds.
        legend_rate: Probability of drawing a legend.
        legend_locations: Allowed legend placement names.
        legend_alpha: Opacity of the legend background.
        occluder_x: Horizontal position or its bounds as a fraction of the
            panel.
        occluder_y: Vertical position or its bounds as a fraction of the panel.
        occluder_width: Occluder width or its bounds as a fraction of the panel.
        occluder_height: Occluder height or its bounds as a fraction of the
            panel.
        occluder_alpha: Opacity of the foreground occluder.
        annotation_rate: Probability of drawing a label in the panel.
        annotation_position: Label position as fractions of the panel size.
        annotation_text: Text of the foreground label.
        font_files: Local font paths keyed by custom family name.
    """

    dpi: float
    left_margin: tuple[float, float]
    bottom_margin: tuple[float, float]
    right_edge: float
    top_edge: float
    fonts: tuple[str, ...]
    font_size: tuple[float, float]
    labels: tuple[tuple[str, str, str, str, str], ...]
    grid_rate: float
    grid_width: float
    palette: tuple[str, ...]
    line_styles: tuple[str, ...]
    markers: tuple[str, ...]
    marker_size: tuple[float, float]
    line_width: tuple[float, float]
    line_alpha: tuple[float, ...]
    band_alpha: float
    errorbar_alpha: float
    errorbar_width: float
    errorbar_stride: int
    errorbar_cap_size: float
    log_uncertainty_limit: float
    clip_left: tuple[float, float]
    clip_right: tuple[float, float]
    legend_rate: float
    legend_locations: tuple[LegendLocation, ...]
    legend_alpha: float
    occluder_x: tuple[float, float]
    occluder_y: tuple[float, float]
    occluder_width: tuple[float, float]
    occluder_height: tuple[float, float]
    occluder_alpha: float
    annotation_rate: float
    annotation_position: tuple[float, float]
    annotation_text: str
    font_files: dict[str, str] = field(default_factory=dict)

    def __hash__(self) -> int:
        """Hash the drawing settings independently of local font paths.

        Returns:
            The hash of drawing settings other than the local font registry.
        """
        values = asdict(self)
        del values["font_files"]
        return hash(tuple(values.values()))

    def __post_init__(self) -> None:
        """Validate layout, stroke, label, and visibility settings.

        Raises:
            ValueError: The drawing ranges, rates, layout, or style options are
                invalid.
        """
        for key in ("font_size", "marker_size", "line_width"):
            low, high = getattr(self, key)
            if not 0 < low <= high < float("inf"):
                raise ValueError(f"{key} must have positive ordered bounds")
        for key in (
            "left_margin",
            "bottom_margin",
            "clip_left",
            "clip_right",
            "occluder_x",
            "occluder_y",
            "occluder_width",
            "occluder_height",
        ):
            low, high = getattr(self, key)
            if not 0 <= low <= high <= 1:
                raise ValueError(f"{key} must have ordered bounds between zero and one")
        for key in (
            "grid_rate",
            "legend_rate",
            "annotation_rate",
            "band_alpha",
            "errorbar_alpha",
            "legend_alpha",
            "occluder_alpha",
            "log_uncertainty_limit",
        ):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be between zero and one")
        for key in ("dpi", "grid_width", "errorbar_width", "errorbar_cap_size"):
            if not 0 < getattr(self, key) < float("inf"):
                raise ValueError(f"{key} must be positive and finite")
        for key in ("fonts", "labels", "line_styles", "markers", "legend_locations"):
            if not getattr(self, key):
                raise ValueError(f"{key} must have at least one value")
        if set(self.font_files) & ({"", "replace"} | DEFAULT_FONTS.keys()):
            raise ValueError(
                "Custom font names must be nonempty and distinct from built-in names"
            )
        for font in self.fonts:
            if font and font not in DEFAULT_FONTS and font not in self.font_files:
                raise ValueError(f"Register a local file for custom font {font!r}")
        if not self.line_alpha or any(not 0 <= alpha <= 1 for alpha in self.line_alpha):
            raise ValueError("line_alpha must contain values between zero and one")
        if self.errorbar_stride < 1:
            raise ValueError("errorbar_stride must be positive")
        if not self.left_margin[1] < self.right_edge <= 1:
            raise ValueError("right_edge must be greater than the left margin")
        if not self.bottom_margin[1] < self.top_edge <= 1:
            raise ValueError("top_edge must be greater than the bottom margin")
        if self.clip_left[1] >= self.clip_right[0]:
            raise ValueError("clip_left must be less than clip_right")
        if any(not 0 <= value <= 1 for value in self.annotation_position):
            raise ValueError("annotation_position must be between zero and one")


class QualityTier(Struct, frozen=True):
    """Weighted resolution, DPI, and effect ranges to draw together.

    Attributes:
        name: Name used to identify the record.
        weight: Relative weight for choosing the quality tier.
        long_side: Inclusive size bounds for the longest image edge in pixels.
        dpi: Dots per inch for the chart or the bounds for that setting.
        jpeg: JPEG quality bounds from 1 to 100.
        blur: Gaussian blur radius or its bounds in pixels.
        noise: Channel noise standard deviation or its bounds in 8-bit levels.
    """

    name: Literal["low", "medium", "high"]
    weight: float
    long_side: tuple[int, int]
    dpi: tuple[float, float]
    jpeg: tuple[int, int]
    blur: tuple[float, float]
    noise: tuple[float, float]

    def __post_init__(self) -> None:
        """Validate the tier name, weight, and sampling ranges.

        Raises:
            ValueError: The image-quality tier or its ranges are invalid.
        """
        if not 0 < self.weight < float("inf"):
            raise ValueError("weight must be positive and finite")
        if not 224 <= self.long_side[0] <= self.long_side[1] <= 1920:
            raise ValueError(
                "long_side must have ordered bounds from 224 to 1920 pixels"
            )
        if not 1 <= self.jpeg[0] <= self.jpeg[1] <= 100:
            raise ValueError("jpeg must have ordered bounds from 1 to 100")
        for low, high in (self.dpi, self.blur, self.noise):
            if not 0 <= low <= high < float("inf"):
                raise ValueError("Quality ranges require ordered nonnegative bounds")
        if not self.dpi[0]:
            raise ValueError("dpi must be positive")


class Observation(Struct, frozen=True):
    """Settings for shared positions, measurement noise, and missing points.

    Attributes:
        shared_grid: Use one set of observation x positions for every series.
        noise_std: Measurement noise standard deviation in data units.
        heteroscedasticity: Increase in noise scale with normalized response
            magnitude.
        dropout_bias: Increase in dropout probability with normalized response
            magnitude.
        outlier_rate: Probability of adding a measurement outlier at one
            observation.
        outlier_scale: Scale of outlier values in measurement units.
        uncertainty_asymmetry: Multiplier for upper uncertainty relative to
            lower uncertainty.
    """

    shared_grid: SharedObservationGrid
    noise_std: ObservationNoiseStd
    heteroscedasticity: ObservationHeteroscedasticity
    dropout_bias: ObservationDropoutBias
    outlier_rate: ObservationOutlierRate
    outlier_scale: ObservationOutlierScale
    uncertainty_asymmetry: ObservationUncertaintyAsymmetry

    def __post_init__(self) -> None:
        """Validate noise, dropout, outlier, and uncertainty settings.

        Raises:
            ValueError: A configured magnitude, probability, or uncertainty
                ratio is invalid.
        """
        if any(
            not 0 <= value < float("inf")
            for value in (self.noise_std, self.heteroscedasticity, self.outlier_scale)
        ):
            raise ValueError("Noise settings must be nonnegative and finite")
        if not 0 <= self.outlier_rate <= 1 or not 0 <= self.dropout_bias <= 1:
            raise ValueError("Observation rates must be between zero and one")
        if not 0 < self.uncertainty_asymmetry < float("inf"):
            raise ValueError("uncertainty_asymmetry must be positive and finite")


class SamplingDistributions(Struct, frozen=True, forbid_unknown_fields=True):
    """Uniform bounds and distribution settings for expression and curve sampling.

    Attributes:
        parameters: Uniform bounds keyed by leaf family and parameter name.
        amplitude: Uniform range for the latent response multiplier.
        offset: Mean and standard deviation of the normal data offset.
        uncertainty: Uniform bounds for observation uncertainty in data units.
        gap_start: Uniform bounds for the gap start on the normalized x axis.
        gap_length: Uniform bounds for the gap length on the normalized x axis.
        jitter: Bounds for jitter as fractions of regular observation spacing.
        cluster_centers: Uniform bounds for center positions on the normalized x
            axis.
        cluster_count: Number of cluster centers to draw for one grid.
        cluster_std: Standard deviation of the spread about a cluster center.
        adaptive_baseline: Minimum weight added to each adaptive interval.
    """

    parameters: dict[str, dict[str, tuple[float, float]]]
    amplitude: tuple[float, float]
    offset: tuple[float, float]
    uncertainty: tuple[float, float]
    gap_start: tuple[float, float]
    gap_length: tuple[float, float]
    jitter: tuple[float, float]
    cluster_centers: tuple[float, float]
    cluster_count: int
    cluster_std: float
    adaptive_baseline: float

    def __hash__(self) -> int:
        """Hash the sampling settings in canonical parameter order.

        Returns:
            The hash of numeric settings and all named bounds.
        """
        bounds = tuple(
            self.parameters[family][name]
            for family, names in EXPRESSION_PARAMETERS.items()
            for name in names
        )
        return hash((bounds, *astuple(self)[1:]))

    def __post_init__(self) -> None:
        """Validate parameter names and numeric distribution bounds.

        Raises:
            ValueError: A parameter name, bound, or distribution setting is
                invalid.
        """
        for family in self.parameters.keys() - EXPRESSION_PARAMETERS.keys():
            raise ValueError(f"Unknown expression family {family}")
        for family, names in EXPRESSION_PARAMETERS.items():
            bounds = self.parameters.get(family, {})
            if bounds.keys() != set(names):
                raise ValueError(
                    f"Expected parameters for {family}: {', '.join(names)}"
                )
            for name, (low, high) in bounds.items():
                if not (isfinite(low) and isfinite(high - low) and low <= high):
                    raise ValueError(f"{family}.{name} requires ordered finite bounds")
        rate = self.parameters["exponential"]["rate"]
        if rate[0] <= 0 <= rate[1] or any(bound / 2 == 0 for bound in rate):
            raise ValueError("exponential.rate bounds must keep rate / 2 nonzero")
        # Leave room for the outer evaluation and the division in the derivative.
        step = EXPRESSION_DERIVATIVE_STEP
        limit = log(float_info.max * step) / (0.5 + step)
        if any(abs(bound) >= limit for bound in rate):
            raise ValueError(
                "exponential.rate bounds exceed the finite evaluation range"
            )
        if self.parameters["peak"]["width_factor"][0] <= 0:
            raise ValueError("peak.width_factor must be positive")
        pole = self.parameters["reciprocal"]["pole"]
        if pole[0] <= 1 and pole[1] >= 0:
            raise ValueError("reciprocal.pole bounds must lie outside [0, 1]")
        rate = self.parameters["chaotic"]["rate"]
        state = self.parameters["chaotic"]["initial_state"]
        if not (0 < rate[0] <= rate[1] <= 4 and 0 < state[0] <= state[1] < 1):
            raise ValueError(
                "chaotic.rate must be in (0, 4] and initial_state in (0, 1)"
            )
        self._validate_observation_ranges()

    def _validate_observation_ranges(self) -> None:
        """Check numeric ranges for curve transforms and observation draws.

        Raises:
            ValueError: A range or distribution parameter is invalid.
        """
        for name, (low, high) in (
            ("amplitude", self.amplitude),
            ("uncertainty", self.uncertainty),
            ("gap_start", self.gap_start),
            ("gap_length", self.gap_length),
            ("jitter", self.jitter),
            ("cluster_centers", self.cluster_centers),
        ):
            if not (isfinite(low) and isfinite(high - low) and low <= high):
                raise ValueError(f"{name} requires ordered finite bounds")
        if self.amplitude[0] <= 0 or self.uncertainty[0] < 0:
            raise ValueError("Use positive amplitude and nonnegative uncertainty")
        if not (
            self.gap_start[0] > 0
            and self.gap_length[0] > 0
            and self.gap_start[1] + self.gap_length[1] < 1
        ):
            raise ValueError("Gap start and length must keep gaps inside (0, 1)")
        if not -0.5 <= self.jitter[0] <= self.jitter[1] <= 0.5:
            raise ValueError("jitter must be within [-0.5, 0.5]")
        if not 0 <= self.cluster_centers[0] <= self.cluster_centers[1] <= 1:
            raise ValueError("cluster_centers must be within [0, 1]")
        if (
            self.cluster_count < 1
            or not 0 <= self.cluster_std < np.inf
            or not 0 < self.adaptive_baseline < np.inf
            or not isfinite(self.offset[0])
            or not 0 <= self.offset[1] < np.inf
        ):
            raise ValueError("Invalid cluster, adaptive, or offset distribution")


def _sampling_defaults() -> SamplingDistributions:
    """Return a fresh distribution record from the packaged defaults.

    Returns:
        A fresh distribution record from the packaged defaults.
    """
    return generation_default("space", "distributions", SamplingDistributions)


class SplitSpace(Struct, frozen=True):
    """Sampling and drawing constraints for a common or named split.

    Attributes:
        instances: Inclusive bounds on the number of curves in one chart.
        observations: Inclusive bounds on the number of observations per curve.
        depth: Inclusive bounds on recursion depth.
        sizes: Allowed image sizes as (width, height) pairs in pixels.
        styles: Allowed or matched plot style names.
        families: Allowed or matched leaf family names.
        operators: Allowed or matched composition operator names.
        sampling: Allowed or selected observation position modes.
        x_scales: Supported x-axis transforms for this sampling space.
        y_scales: Supported y-axis transforms for this sampling space.
        choices: Conditional groups of weighted categorical assignments.
        draws: Named draws that can refer to preceding selector values.
        exclude: Holdout rules that reject a matching scene.
        require: Holdout rules that an accepted scene must match.
        attempts: Maximum number of candidate draws.
        provenance: Expression digest or constraints on its allowed hash
            buckets.
        provenance_salt: Salt that identifies the provenance reservation
            namespace.
        missing_rate: Probability of an observation dropout or a sampling gap.
        overlap_rate: Probability of reusing a prior curve for overlap.
        occlusion_rate: Probability of drawing a foreground occluder.
        errorbar_rate: Probability of drawing error bars on a curve.
        band_rate: Probability of drawing an uncertainty band on a curve.
        clip_rate: Probability of restricting the x-axis limits.
        blur: Gaussian blur radius or its bounds in pixels.
        noise: Channel noise standard deviation or its bounds in 8-bit levels.
        jpeg_quality: JPEG encoder quality or its bounds. None skips
            compression.
        antialias: Available antialias settings or the resolved setting.
        sample_step: Distance in pixels between target path samples.
        observation_domain: Increasing x data bounds used to normalize the
            expression.
        drawing: Settings for drawing and styling the chart.
        reverse_x: Reverse the x data axis.
        reverse_y: Reverse the y data axis.
        node_budget: Maximum number of nodes in one expression tree.
        scene_case: Generation preset for a specific scene condition.
        presentation: Normal, sparkline, or vertical-time chart presentation.
        quality: Weighted image-quality tiers or the selected tier.
        aspect_ratios: Allowed width-to-height ratios as integer pairs.
        observation: Measurement noise, dropout, and shared-grid settings.
        distributions: Parameter bounds and related curve and observation
            settings.
    """

    instances: tuple[int, int] = generation_default(
        "space", "instances", tuple[int, int]
    )
    observations: tuple[int, int] = generation_default(
        "space", "observations", tuple[int, int]
    )
    depth: tuple[int, int] = generation_default("space", "depth", tuple[int, int])
    sizes: tuple[tuple[int, int], ...] = generation_default(
        "space", "sizes", tuple[tuple[int, int], ...]
    )
    styles: tuple[str, ...] = generation_default("space", "styles", tuple[str, ...])
    families: tuple[str, ...] = generation_default("space", "families", tuple[str, ...])
    operators: tuple[str, ...] = generation_default(
        "space", "operators", tuple[str, ...]
    )
    sampling: tuple[str, ...] = generation_default("space", "sampling", tuple[str, ...])
    x_scales: tuple[AxisScale, ...] = generation_default(
        "space", "x_scales", tuple[AxisScale, ...]
    )
    y_scales: tuple[AxisScale, ...] = generation_default(
        "space", "y_scales", tuple[AxisScale, ...]
    )
    choices: tuple[Choice, ...] = ()
    draws: tuple[Draw, ...] = ()
    exclude: tuple[Holdout, ...] = ()
    require: tuple[Holdout, ...] = ()
    attempts: int = generation_default("space", "attempts", int)
    # Assign each expression to a disjoint bucket range.
    provenance: tuple[int, int, int] | None = None
    provenance_salt: str = ""
    missing_rate: float = generation_default("space", "missing_rate", float)
    overlap_rate: float = generation_default("space", "overlap_rate", float)
    occlusion_rate: float = generation_default("space", "occlusion_rate", float)
    errorbar_rate: float = generation_default("space", "errorbar_rate", float)
    band_rate: float = generation_default("space", "band_rate", float)
    clip_rate: float = generation_default("space", "clip_rate", float)
    blur: tuple[float, float] = generation_default("space", "blur", tuple[float, float])
    noise: tuple[float, float] = generation_default(
        "space", "noise", tuple[float, float]
    )
    jpeg_quality: tuple[int, int] | None = generation_default(
        "space", "jpeg_quality", tuple[int, int]
    )
    antialias: tuple[bool, ...] = generation_default(
        "space", "antialias", tuple[bool, ...]
    )
    sample_step: float = generation_default("space", "sample_step", float)

    observation_domain: tuple[float, float] = generation_default(
        "space", "observation_domain", tuple[float, float]
    )
    drawing: Drawing = field(
        default_factory=lambda: generation_default("space", "drawing", Drawing)
    )
    reverse_x: bool = generation_default("space", "reverse_x", bool)
    reverse_y: bool = generation_default("space", "reverse_y", bool)
    node_budget: int = generation_default("space", "node_budget", int)
    scene_case: SceneCase = cast(
        SceneCase, generation_default("space", "scene_case", str)
    )
    presentation: Presentation = cast(
        Presentation, generation_default("space", "presentation", str)
    )
    quality: tuple[QualityTier, ...] = generation_default(
        "space", "quality", tuple[QualityTier, ...]
    )
    aspect_ratios: tuple[tuple[int, int], ...] = generation_default(
        "space", "aspect_ratios", tuple[tuple[int, int], ...]
    )
    observation: Observation = generation_default("space", "observation", Observation)
    distributions: SamplingDistributions = field(default_factory=_sampling_defaults)

    def __post_init__(self) -> None:
        """Validate split domain, ranges, and rendering settings."""
        self._validate_domain()
        self._validate_ranges()
        self._validate_render_settings()

    def _validate_domain(self) -> None:
        """Check that the observation domain suits each enabled scale and grid.

        Raises:
            ValueError: The domain is invalid for at least one selected scale or
                grid.
        """
        low, high = self.observation_domain
        if not (-np.inf < low < high < np.inf) or not np.isfinite(high - low):
            raise ValueError("observation_domain must have increasing finite bounds")
        if any(scale.kind == "log" for scale in self.x_scales) and low <= 0:
            raise ValueError("observation_domain must be positive for log x scales")
        if any(scale.kind == "exponential" for scale in self.x_scales) and (
            low < -700 or high > 700
        ):
            raise ValueError(
                "observation_domain must be within ±700 for exponential x scales"
            )
        if (
            any(scale.kind == "logit" for scale in self.x_scales)
            and not 0 < low < high < 1
        ):
            raise ValueError(
                "observation_domain must be inside (0, 1) for logit x scales"
            )
        if "log" in self.sampling and low <= 0:
            raise ValueError("observation_domain must be positive for a log grid")

    def _validate_ranges(self) -> None:
        """Check bounds on chart sizes, observation counts, and sampling ranges.

        Raises:
            ValueError: A count, size, or sampling range is invalid.
        """
        if not 1 <= self.node_budget <= 511:
            raise ValueError("node_budget must be between 1 and 511")
        if not self.aspect_ratios or any(min(pair) <= 0 for pair in self.aspect_ratios):
            raise ValueError("aspect_ratios must contain positive integer pairs")
        if len({tier.name for tier in self.quality}) != len(self.quality):
            raise ValueError("Quality tier names must be unique")
        for pair in (self.instances, self.observations, self.depth, *self.sizes):
            if len(pair) != 2 or any(type(value) is not int for value in pair):
                raise ValueError(
                    "Counts, depth, and dimensions require pairs of integers"
                )
        if type(self.attempts) is not int:
            raise ValueError("Attempts must be an integer")
        for low, high, minimum in (
            *[(*pair, 1) for pair in (self.instances, self.observations)],
            (*self.depth, 0),
            (*self.blur, 0),
            (*self.noise, 0),
        ):
            if not 0 <= minimum <= low <= high or not np.isfinite(high):
                raise ValueError("Invalid sampling range")
        if self.observations[0] < 2 or self.depth[1] > 8 or self.instances[1] >= 65535:
            raise ValueError(
                "Use at least two observations, depth at most 8, and fewer than 65535 instances"
            )

    def _validate_render_settings(self) -> None:
        """Check renderer choices, probabilities, effects, and provenance.

        Raises:
            ValueError: An option, probability, or provenance interval is
                invalid.
        """
        for values, support in (
            (self.styles, STYLES),
            (self.families, FAMILIES),
            (self.operators, OPERATORS),
            (self.sampling, SAMPLING),
        ):
            if not values or not set(values).issubset(support):
                raise ValueError(f"Invalid choices {values}")
        if not self.sizes or any(min(size) < 96 for size in self.sizes):
            raise ValueError("Image dimensions must be at least 96 pixels")
        if (
            not self.x_scales
            or not self.y_scales
            or not self.antialias
            or self.attempts < 1
            or not np.isfinite(self.sample_step)
            or self.sample_step <= 0
        ):
            raise ValueError("Invalid rendering configuration")
        for rate in (
            self.missing_rate,
            self.overlap_rate,
            self.occlusion_rate,
            self.errorbar_rate,
            self.band_rate,
            self.clip_rate,
        ):
            if not 0 <= rate <= 1:
                raise ValueError("Rates must be between zero and one")
        if self.jpeg_quality is not None and (
            len(self.jpeg_quality) != 2
            or any(type(value) is not int for value in self.jpeg_quality)
            or not 1 <= self.jpeg_quality[0] <= self.jpeg_quality[1] <= 100
        ):
            raise ValueError("JPEG quality must be between 1 and 100")
        if self.provenance is not None:
            if len(self.provenance) != 3 or any(
                type(value) is not int for value in self.provenance
            ):
                raise ValueError("Provenance requires three integers")
            lower, upper, buckets = self.provenance
            if not 0 <= lower < upper <= buckets:
                raise ValueError("Invalid provenance buckets")


def space_settings(
    space: SplitSpace, *, include_font_paths: bool = True
) -> dict[str, Any]:
    """Return settings without an empty registry or machine paths, as requested.

    Args:
        space: Sampling and drawing settings for the split.
        include_font_paths: Keep local font paths when true. Keep only their
            names otherwise.

    Returns:
        Settings without an empty registry or machine paths, as requested.
    """
    values: dict[str, Any] = to_builtins(space)
    values["x_scales"] = tuple(scale.settings() for scale in space.x_scales)
    values["y_scales"] = tuple(scale.settings() for scale in space.y_scales)
    # Retain sample identity and archive settings for pre-distribution configs.
    if space.distributions == _DEFAULT_DISTRIBUTIONS:
        values.pop("distributions")
    files = values["drawing"].pop("font_files")
    if files and include_font_paths:
        values["drawing"]["font_files"] = files
    elif files:
        values["drawing"]["font_files"] = sorted(files)
    return values


_DEFAULT_DISTRIBUTIONS = _sampling_defaults()
DEFAULT_SPACE = SplitSpace()
