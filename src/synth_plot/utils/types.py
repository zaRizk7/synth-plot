"""Shared layouts, reduction options, and the Array API operations."""

import builtins
from collections.abc import Callable, Sequence
from typing import (
    Annotated,
    Literal,
    Protocol,
    Self,
    TypedDict,
    overload,
    runtime_checkable,
)

from array_api_compat import array_namespace, is_numpy_array

from .metadata import describe_field

type BoxFormat = Literal["xyxy", "xywh", "cxcywh"]
type BoxCoding = BoxFormat | Literal["dxdydwdh"]


@runtime_checkable
class Array(Protocol):
    """Array operations used for layout arithmetic and score indexing."""

    @property
    def dtype(self) -> object: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def device(self) -> object: ...
    def __getitem__(self, key: object, /) -> Self: ...
    def __setitem__(self, key: object, value: Self, /) -> None: ...
    def __add__(self, other: "Array | float", /) -> Self: ...
    def __radd__(self, other: float, /) -> Self: ...
    def __sub__(self, other: "Array | float", /) -> Self: ...
    def __mul__(self, other: "Array | float", /) -> Self: ...
    def __truediv__(self, other: "Array | float", /) -> Self: ...
    def __neg__(self) -> Self: ...
    def __pow__(self, other: int, /) -> Self: ...
    def __gt__(self, other: "Array | float", /) -> Self: ...
    def __ge__(self, other: "Array | float", /) -> Self: ...
    def __lt__(self, other: "Array | float", /) -> Self: ...
    def __le__(self, other: "Array | float", /) -> Self: ...
    def __and__(self, other: "Array", /) -> Self: ...
    def __or__(self, other: "Array", /) -> Self: ...
    def __invert__(self) -> Self: ...
    def __bool__(self) -> bool: ...
    def __int__(self) -> int: ...
    def __float__(self) -> float: ...


class IntegerLimits(Protocol):
    """Range of an integer array dtype."""

    min: int
    max: int


class LinearAlgebra(Protocol):
    """Array API linear algebra operations used by numeric helpers."""

    def vector_norm(self, array: Array, /, *, axis: int, ord: float) -> Array: ...


class ArrayNamespace(Protocol):
    """Array API operations used by the shared numeric helpers."""

    bool: object
    float32: object
    float64: object
    int64: object
    linalg: LinearAlgebra

    def isdtype(
        self, dtype: object, kind: str | tuple[str, ...], /
    ) -> builtins.bool: ...
    def iinfo(self, dtype: object, /) -> IntegerLimits: ...
    def astype(self, array: Array, dtype: object, /) -> Array: ...
    def concat[A: Array](self, arrays: Sequence[A], /, *, axis: int) -> A: ...
    def stack(self, arrays: Sequence[Array], /, *, axis: int) -> Array: ...
    def log[A: Array](self, array: A, /) -> A: ...
    def exp[A: Array](self, array: A, /) -> A: ...
    def abs(self, array: Array, /) -> Array: ...
    def atan2(self, left: Array, right: Array, /) -> Array: ...
    def isfinite(self, array: Array, /) -> Array: ...
    def all(self, array: Array, /, *, axis: int | None = None) -> Array: ...
    def any(
        self, array: Array, /, *, axis: int | tuple[int, ...] | None = None
    ) -> Array: ...
    def max(self, array: Array, /, *, axis: int) -> Array: ...
    def min(self, array: Array, /, *, axis: int) -> Array: ...
    def mean(self, array: Array, /) -> Array: ...
    def sort(self, array: Array, /) -> Array: ...
    def sum(
        self, array: Array, /, *, axis: int | tuple[int, ...] | None = None
    ) -> Array: ...
    def count_nonzero(self, array: Array, /) -> Array: ...
    def cumulative_sum(self, array: Array, /, *, axis: int) -> Array: ...
    def argsort(
        self, array: Array, /, *, descending: builtins.bool = False
    ) -> Array: ...
    def unique_values(self, array: Array, /) -> Array: ...
    def equal(self, left: Array, right: Array | float, /) -> Array: ...
    def not_equal(self, left: Array, right: Array | float, /) -> Array: ...
    def nonzero(self, array: Array, /) -> tuple[Array, ...]: ...
    def arange(self, stop: int, /, *, dtype: object, device: object) -> Array: ...
    def full(
        self,
        shape: tuple[int, ...],
        fill_value: float,
        /,
        *,
        dtype: object,
        device: object,
    ) -> Array: ...
    def zeros(
        self, shape: tuple[int, ...], /, *, dtype: object, device: object
    ) -> Array: ...
    def ones_like(self, array: Array, /, *, dtype: object) -> Array: ...
    def zeros_like[A: Array](self, array: A, /, *, dtype: object = None) -> A: ...
    def asarray(self, value: object, /, *, dtype: object, device: object) -> Array: ...
    def clip(self, array: Array, minimum: float, maximum: float | None, /) -> Array: ...
    def maximum(self, left: Array, right: Array, /) -> Array: ...
    def minimum(self, left: Array, right: Array, /) -> Array: ...
    def broadcast_to(self, array: Array, shape: tuple[int, ...], /) -> Array: ...
    def reshape(
        self,
        array: Array,
        shape: tuple[int, ...],
        /,
        *,
        copy: builtins.bool | None = None,
    ) -> Array: ...
    def searchsorted(self, array: Array, values: Array, /, *, side: str) -> Array: ...
    def take[A: Array](self, array: A, indices: Array, /, *, axis: int) -> A: ...
    @overload
    def where[A: Array](
        self, condition: Array, left: Array | float, right: A, /
    ) -> A: ...
    @overload
    def where[A: Array](self, condition: Array, left: A, right: float, /) -> A: ...


def array_of(values: object) -> tuple[ArrayNamespace, Array]:
    """Narrow one input to an array and find its namespace.

    Returns:
        The namespace and the original array.

    Raises:
        TypeError: The input is not an array.
    """
    if not isinstance(values, Array):
        raise TypeError("Expected arrays from one Array API namespace")
    xp: ArrayNamespace = array_namespace(values)
    return xp, values


def aligned_arrays(
    first: object, second: object, *, same_shape: bool = False
) -> tuple[ArrayNamespace, Array, Array]:
    """Check that two arrays share a namespace and a device.

    Returns:
        The common namespace and both original arrays.

    Raises:
        TypeError: An input is not an array, or the arrays differ in namespace
            or device.
        ValueError: `same_shape` is set and the shapes differ.
    """
    if not isinstance(first, Array) or not isinstance(second, Array):
        raise TypeError("Expected arrays from one Array API namespace")
    xp: ArrayNamespace = array_namespace(first, second)
    if first.device != second.device:
        raise TypeError("Arrays must be on the same device")
    if same_shape and first.shape != second.shape:
        raise ValueError("Arrays must have the same shape")
    return xp, first, second


def floating_dtype(xp: ArrayNamespace, left: Array, right: Array) -> object:
    """Choose a common floating dtype with at least float32 precision.

    Returns:
        float64 for a float64 input or a pair of NumPy inputs without floats,
        and float32 otherwise.
    """
    if xp.float64 in (left.dtype, right.dtype) or (
        is_numpy_array(left)
        and not any(xp.isdtype(item.dtype, "real floating") for item in (left, right))
    ):
        return xp.float64
    return xp.float32


type LabelAverage = Literal["macro", "micro", "weighted"] | None
type BatchReduction = Literal[
    "mean", "combine_then_score", "batchmean", "instance_mean", "none"
]
type LossReduction = Literal["batchmean", "instance_mean", "none"]


class BatchReductionOptions(TypedDict, total=False):
    """Keyword options for a metric without explicit label selection."""

    batch_axis: Literal[0] | None
    batch_reduction: BatchReduction


class ReductionOptions(BatchReductionOptions, total=False):
    """Keyword options for a metric with label averaging."""

    label_average: LabelAverage


class MetricScalar(Protocol):
    """Arithmetic needed to average Python or on-device scores."""

    def __add__(self, other: Self, /) -> Self: ...
    def __mul__(self, other: int, /) -> Self: ...
    def __truediv__(self, other: int, /) -> Self: ...


type ChartScore[S] = S | dict[int, S | None] | None
type MetricResult[S] = ChartScore[S] | list[ChartScore[S]] | list[S]

type _ContributionValue[T] = Annotated[
    T, describe_field("Statistics for one chart and label.")
]
type _ContributionWeight = Annotated[
    int, describe_field("Number of eligible truth entries used for weighting.")
]
type _ReductionScore[T, S] = Annotated[
    Callable[[T], S | None],
    describe_field("Score the statistics. Return None when the score is undefined."),
]
type _ReductionMerge[T] = Annotated[
    Callable[[Sequence[T]], T] | None,
    describe_field("Merge statistics before scoring. None disables this merge."),
]
type _ReductionTerms[T, S] = Annotated[
    Callable[[T], Sequence[S]] | None,
    describe_field("Read independent terms. None disables term reduction."),
]
type _ReductionMergeLabels[T] = Annotated[
    Callable[[Sequence[T]], T] | None,
    describe_field("Merge labels for micro averaging. None uses the merge callback."),
]
