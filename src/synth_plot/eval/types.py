"""Types for series matches and robustness measurements."""

from collections.abc import Sequence
from typing import Annotated

from ..sample.types import JSON
from ..utils.metadata import describe_field

type _SeriesPairs = Sequence[tuple[int, int]]
type _Conditions[T] = dict[str, tuple[T, ...]]
type _ScenarioGroups = dict[str, dict[tuple[int, ...], str]]
type _Pairs = Annotated[
    list[JSON],
    describe_field("Ordered paired measurement records."),
]
type _Relative = Annotated[
    dict[str, float],
    describe_field("Eligible scores relative to each clean sample, keyed by ID."),
]
type _Deltas = Annotated[
    list[float],
    describe_field("Paired score differences from the clean chart."),
]
type _Consistency = Annotated[
    list[float],
    describe_field("Per-sample structural similarity values where measured."),
]
type _Flips = Annotated[int, describe_field("Count of paired decisions that changed.")]
type _Destroyed = Annotated[
    int,
    describe_field("Number of views that failed the visibility floor."),
]
