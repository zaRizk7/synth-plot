"""Field types for chart warps and corruptions."""

from typing import Annotated, Literal

from msgspec import Struct

from ..utils.metadata import describe_field

type Kind = Literal[
    "blur", "noise", "brightness", "shift", "jpeg", "occlusion", "thumbnail"
]
type _Split = Annotated[
    Literal["train", "validation", "test"],
    describe_field("Name of the sample split."),
]
type _Levels = Annotated[
    tuple[float, float, float, float, float],
    describe_field("Parameter settings for the five increasing severity levels."),
]
type _BootstrapDraws = Annotated[
    int,
    describe_field("Number of bootstrap resamples per measured condition."),
]
type _ImageFloor = Annotated[
    float,
    describe_field("Lower image similarity bound used in condition scoring."),
]
type _VisibilityFloor = Annotated[
    float,
    describe_field("Lower visible geometry bound used in condition scoring."),
]
type _Version = Annotated[
    int,
    describe_field("Version of this record or reference format."),
]
type _Family[T] = Annotated[
    dict[Kind, T],
    describe_field("Corruption settings keyed by family name."),
]
type _Scenarios = Annotated[
    dict[str, tuple[Kind, ...]],
    describe_field("Named combinations of corruption steps."),
]
type _Report[T] = Annotated[
    T,
    describe_field("Settings shared across the evaluated conditions."),
]
type _Kind = Annotated[Kind, describe_field("Corruption family name.")]
type _Severity = Annotated[int, describe_field("Severity from one to five.")]
type _Scale = Annotated[
    tuple[float, float],
    describe_field("Scale factors for the x and y image coordinates."),
]
type _Offset = Annotated[
    tuple[float, float],
    describe_field("Pixel offsets added to the scaled source coordinates."),
]
type _Size = Annotated[
    tuple[int, int],
    describe_field("Output width and height in pixels."),
]
type _Antialias = Annotated[
    bool,
    describe_field("Whether the image was resized with an antialiased filter."),
]


class _StepFlag(Struct, frozen=True):
    """The sampler flag of one recorded warp step.

    The affine fields of the step are read as a `Warp`, so this record holds
    only what the affine does not: whether the image was resized with an
    antialiased filter.
    """

    antialias: _Antialias = False
