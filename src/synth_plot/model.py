"""Public configuration and sample types."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Annotated, Any, Literal, cast

import msgspec
import numpy as np
from numpy.typing import NDArray

from .defaults import generation_default
from .font_assets import DEFAULT_FONTS

Array = NDArray[Any]
Points = NDArray[np.float64]
type JSON = None | bool | int | float | str | list[JSON] | dict[str, JSON]

FAMILIES = (
    "linear",
    "quadratic",
    "exponential",
    "sigmoid",
    "spectral",
    "step",
    "peak",
    "stochastic",
    "chaotic",
    "damped",
    "sawtooth",
    "reciprocal",
    "growth",
)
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


_AXIS_DEFAULTS: dict[str, Any] = {
    "kind": "linear",
    "knots": (),
    "linthresh": 0.2,
    "power": 1.5,
}


class _AxisScaleMeta(msgspec.StructMeta):
    def __call__(cls, *args: Any, **kwargs: Any) -> AxisScale:
        # Direct construction wrote all fields in the original spec encoder.
        for name in tuple(_AXIS_DEFAULTS)[len(args) :]:
            kwargs.setdefault(name, _AXIS_DEFAULTS[name])
        return cast(AxisScale, super().__call__(*args, **kwargs))


class AxisScale(msgspec.Struct, frozen=True, metaclass=_AxisScaleMeta):
    # Decoders leave absent fields unset to retain the archived encoding.
    kind: Annotated[
        Literal[
            "linear", "log", "exponential", "symlog", "custom", "logit", "power", "date"
        ],
        msgspec.Meta(extra_json_schema={"default": _AXIS_DEFAULTS["kind"]}),
    ] = cast(Any, msgspec.UNSET)
    knots: Annotated[
        tuple[tuple[float, float], ...],
        msgspec.Meta(extra_json_schema={"default": _AXIS_DEFAULTS["knots"]}),
    ] = cast(Any, msgspec.UNSET)
    linthresh: Annotated[
        float, msgspec.Meta(extra_json_schema={"default": _AXIS_DEFAULTS["linthresh"]})
    ] = cast(Any, msgspec.UNSET)
    power: Annotated[
        float, msgspec.Meta(extra_json_schema={"default": _AXIS_DEFAULTS["power"]})
    ] = cast(Any, msgspec.UNSET)

    def __getattribute__(self, name: str) -> Any:
        value = super().__getattribute__(name)
        return _AXIS_DEFAULTS[name] if value is msgspec.UNSET else value

    def settings(self) -> dict[str, Any]:
        """Return every effective value for config and annotation records."""
        return {name: getattr(self, name) for name in _AXIS_DEFAULTS}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AxisScale):
            return NotImplemented
        return self.settings() == other.settings()

    def __hash__(self) -> int:
        return hash(tuple(self.settings().values()))

    def __post_init__(self) -> None:
        if self.kind not in (
            "linear",
            "log",
            "exponential",
            "symlog",
            "custom",
            "logit",
            "power",
            "date",
        ):
            raise ValueError("Unknown scale")
        if not np.isfinite(self.linthresh) or self.linthresh <= 0:
            raise ValueError("linthresh must be positive and finite")
        if not 0.1 <= self.power <= 8:
            raise ValueError("power must be between 0.1 and 8")
        if self.kind == "custom":
            knots = np.asarray(self.knots)
            if (
                knots.ndim != 2
                or knots.shape[1] != 2
                or len(knots) < 2
                or not np.all(np.isfinite(knots))
                or not np.all(np.diff(knots, axis=0) > 0)
            ):
                raise ValueError("Custom scale knots must increase on both axes")

    def _custom(self, values: Points, inverse: bool) -> Points:
        knots = np.asarray(self.knots, dtype=float)
        x, y = knots.T[::-1] if inverse else knots.T
        low = y[0] + (values - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
        high = y[-1] + (values - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
        return np.asarray(
            np.where(
                values < x[0],
                low,
                np.where(values > x[-1], high, np.interp(values, x, y)),
            ),
            dtype=np.float64,
        )

    def forward(self, values: Points) -> Points:
        if self.kind == "power":
            return np.sign(values) * np.abs(values) ** self.power
        if self.kind == "logit":
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log(values / (1 - values))
        if self.kind == "log":
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log10(values)
        if self.kind == "exponential":
            return np.exp(values)
        if self.kind == "symlog":
            ratio = np.abs(values) / self.linthresh
            linear = 10 / 9
            return (
                np.sign(values)
                * self.linthresh
                * np.where(
                    ratio <= 1, ratio * linear, linear + np.log10(np.maximum(ratio, 1))
                )
            )
        if self.kind == "custom":
            return self._custom(values, False)
        return values

    def inverse(self, values: Points) -> Points:
        if self.kind == "power":
            return np.sign(values) * np.abs(values) ** (1 / self.power)
        if self.kind == "logit":
            return (1 + np.tanh(values / 2)) / 2
        if self.kind == "log":
            return 10.0**values
        if self.kind == "exponential":
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log(values)
        if self.kind == "symlog":
            ratio = np.abs(values) / self.linthresh
            linear = 10 / 9
            return (
                np.sign(values)
                * self.linthresh
                * np.where(
                    ratio <= linear,
                    ratio / linear,
                    10.0 ** np.maximum(ratio - linear, 0),
                )
            )
        if self.kind == "custom":
            return self._custom(values, True)
        return values


Tier = Literal["observable", "derived", "ambiguous", "privileged"]


class Profile(msgspec.Struct, frozen=True):
    points: bool = generation_default("profile", "points", bool)
    anatomy: bool = generation_default("profile", "anatomy", bool)
    mathematics: bool = generation_default("profile", "mathematics", bool)
    masks: bool = generation_default("profile", "masks", bool)
    fields: bool = generation_default("profile", "fields", bool)
    field_radius: float = generation_default("profile", "field_radius", float)
    landmarks: bool = generation_default("profile", "landmarks", bool)

    affinity_steps: tuple[tuple[int, int], ...] = generation_default(
        "profile", "affinity_steps", tuple[tuple[int, int], ...]
    )
    landmark_sigma: float = generation_default("profile", "landmark_sigma", float)
    targets: tuple[str, ...] | None = None
    tiers: tuple[Tier, ...] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.field_radius) or self.field_radius <= 0:
            raise ValueError("field_radius must be positive and finite")
        if not np.isfinite(self.landmark_sigma) or self.landmark_sigma <= 0:
            raise ValueError("landmark_sigma must be positive and finite")
        if not self.affinity_steps or (0, 0) in self.affinity_steps:
            raise ValueError("affinity_steps must contain nonzero offsets")


class Choice(msgspec.Struct, frozen=True):
    """A weighted conditional or joint sampling choice."""

    probability: float = 1.0
    when: tuple[tuple[str, str], ...] = ()
    values: tuple[tuple[str, str], ...] = ()


class Draw(msgspec.Struct, frozen=True):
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
    when: dict[str, str] = msgspec.field(default_factory=dict)


class Holdout(msgspec.Struct, frozen=True):
    """Exclude or require scenes that match every specified criterion."""

    families: tuple[str, ...] = ()
    operators: tuple[str, ...] = ()
    styles: tuple[str, ...] = ()
    sampling: tuple[str, ...] = ()
    complexity: tuple[int, int] | None = None
    parameters: tuple[tuple[str, int, float, float], ...] = ()
    compositions: tuple[str, ...] = ()


LegendLocation = Literal[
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


class Drawing(msgspec.Struct, frozen=True):
    """Settings for chart layout and paint. Widths and sizes use points."""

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
    font_files: dict[str, str] = msgspec.field(default_factory=dict)

    def __hash__(self) -> int:
        values = msgspec.structs.asdict(self)
        del values["font_files"]
        return hash(tuple(values.values()))

    def __post_init__(self) -> None:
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


class QualityTier(msgspec.Struct, frozen=True):
    name: Literal["low", "medium", "high"]
    weight: float
    long_side: tuple[int, int]
    dpi: tuple[float, float]
    jpeg: tuple[int, int]
    blur: tuple[float, float]
    noise: tuple[float, float]

    def __post_init__(self) -> None:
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


class Observation(msgspec.Struct, frozen=True):
    shared_grid: bool
    noise_std: float
    heteroscedasticity: float
    dropout_bias: float
    outlier_rate: float
    outlier_scale: float
    uncertainty_asymmetry: float

    def __post_init__(self) -> None:
        if any(
            not 0 <= value < float("inf")
            for value in (self.noise_std, self.heteroscedasticity, self.outlier_scale)
        ):
            raise ValueError("Noise settings must be nonnegative and finite")
        if not 0 <= self.outlier_rate <= 1 or not 0 <= self.dropout_bias <= 1:
            raise ValueError("Observation rates must be between zero and one")
        if not 0 < self.uncertainty_asymmetry < float("inf"):
            raise ValueError("uncertainty_asymmetry must be positive and finite")


SceneCase = Literal["random", "crossing", "overlap", "narrow_peak", "aliased_peak"]


Presentation = Literal["standard", "sparkline", "vertical_time"]


class SamplingDistributions(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Uniform bounds and distribution settings for expression and curve sampling."""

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
        bounds = tuple(
            self.parameters[family][name]
            for family, names in EXPRESSION_PARAMETERS.items()
            for name in names
        )
        return hash((bounds, *msgspec.structs.astuple(self)[1:]))

    def __post_init__(self) -> None:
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
        if rate[0] <= 0 <= rate[1]:
            raise ValueError("exponential.rate bounds cannot include zero")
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
    return generation_default("space", "distributions", SamplingDistributions)


_DEFAULT_DISTRIBUTIONS = _sampling_defaults()


class SplitSpace(msgspec.Struct, frozen=True):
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
    drawing: Drawing = msgspec.field(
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
    distributions: SamplingDistributions = msgspec.field(
        default_factory=_sampling_defaults
    )

    def __post_init__(self) -> None:
        self._validate_domain()
        self._validate_ranges()
        self._validate_render_settings()

    def _validate_domain(self) -> None:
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


DEFAULT_SPACE = SplitSpace()


def space_settings(
    space: SplitSpace, *, include_font_paths: bool = True
) -> dict[str, Any]:
    """Return settings without an empty registry or machine paths, as requested."""
    values: dict[str, Any] = msgspec.to_builtins(space)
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


class Instance(msgspec.Struct):
    id: int
    observations_data: Points
    observations_image: Points
    observed: NDArray[np.bool_]
    path_data: Points
    path_image: Points
    edges: NDArray[np.int64]
    visible: NDArray[np.bool_]
    clipped: NDArray[np.bool_]
    ambiguous: NDArray[np.bool_]
    visibility: NDArray[np.float32]
    observation_count: int = 0
    attributes: dict[str, JSON] = msgspec.field(default_factory=dict)

    @property
    def occluded(self) -> NDArray[np.bool_]:
        """Mark points inside the plot that fail the visibility threshold."""
        return ~self.clipped & ~self.visible


class Coordinates(msgspec.Struct, frozen=True):
    """Pixel edge coordinates with image origin at the top left."""

    x: AxisScale
    y: AxisScale
    scale: tuple[float, float]
    offset: tuple[float, float]
    plot_bounds: tuple[float, float, float, float] | None = None

    def settings(self) -> dict[str, Any]:
        """Return the full coordinate record used in stored annotations."""
        fields: dict[str, Any] = msgspec.to_builtins(self)
        fields["x"] = self.x.settings()
        fields["y"] = self.y.settings()
        return fields

    def to_plot_area(self, data: Points) -> Points:
        """Map data to the unit plot area. The first axis limits map to zero."""
        if self.plot_bounds is None:
            raise ValueError("This chart has no stored plot bounds")
        left, bottom, right, top = self.plot_bounds
        return (self.to_image(data) - (left, bottom)) / (right - left, top - bottom)

    def from_plot_area(self, plot: Points) -> Points:
        """Map unit plot-area coordinates back to data coordinates."""
        if self.plot_bounds is None:
            raise ValueError("This chart has no stored plot bounds")
        left, bottom, right, top = self.plot_bounds
        return self.to_data(plot * (right - left, top - bottom) + (left, bottom))

    def to_centered(self, data: Points) -> Points:
        """Map data to plot-area coordinates with the origin at the center."""
        return self.to_plot_area(data) - 0.5

    def to_image(self, data: Points) -> Points:
        scaled = np.column_stack(
            (self.x.forward(data[:, 0]), self.y.forward(data[:, 1]))
        )
        return scaled * self.scale + self.offset

    def to_data(self, image: Points) -> Points:
        scaled = (image - self.offset) / self.scale
        return np.column_stack(
            (self.x.inverse(scaled[:, 0]), self.y.inverse(scaled[:, 1]))
        )


class Sample(msgspec.Struct):
    image: NDArray[np.uint8]
    instances: list[Instance]
    maps: Mapping[str, Array]
    metadata: dict[str, JSON]
    coordinates: Coordinates

    def to_image(self, data: Points) -> Points:
        return self.coordinates.to_image(data)

    def to_data(self, image: Points) -> Points:
        return self.coordinates.to_data(image)
