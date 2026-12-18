"""Compose chart contributions before or after scoring."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import wraps
from inspect import BoundArguments, Parameter, Signature, signature
from typing import Protocol, get_args, runtime_checkable

from msgspec import Struct

from . import types
from .types import (
    Array,
    ArrayNamespace,
    BatchReduction,
    BatchReductionOptions,
    ChartScore,
    LabelAverage,
    LossReduction,
    MetricResult,
    MetricScalar,
    ReductionOptions,
    aligned_arrays,
)


def reduce_loss_terms(
    xp: ArrayNamespace,
    terms: Array,
    eligible: Array,
    *,
    chart_count: int,
    reduction: LossReduction,
) -> Array:
    """Reduce eligible loss terms without leaving the device or graph.

    Returns:
        Terms with zero in excluded slots, or their sum divided by the
        requested count. A zero denominator gives a graph-connected zero.

    Raises:
        ValueError: The reduction is unknown.
    """
    masked = xp.where(eligible, terms, 0)
    if reduction == "none":
        return masked
    total = xp.sum(masked)
    if reduction == "batchmean":
        return total / max(1, chart_count)
    if reduction == "instance_mean":
        count = xp.sum(xp.astype(eligible, terms.dtype))
        return total / xp.where(count > 0, count, 1)
    raise ValueError(f"Unknown loss reduction {reduction!r}")


class Contribution[T](Struct, frozen=True):
    """One chart and label's statistics and its eligible truth weight."""

    value: types._ContributionValue[T]
    weight: types._ContributionWeight


class MetricReducer[T, S: MetricScalar](Struct, frozen=True):
    """Score and merge chart statistics with the same rules as direct metrics."""

    score: types._ReductionScore[T, S]
    merge: types._ReductionMerge[T] = None
    terms: types._ReductionTerms[T, S] = None
    merge_labels: types._ReductionMergeLabels[T] = None

    def reduce(
        self,
        charts: Sequence[Mapping[int, Contribution[T] | None]],
        *,
        label_average: LabelAverage = "macro",
        batch_reduction: BatchReduction = "mean",
    ) -> MetricResult[S]:
        """Apply label averaging and then reduce the selected charts.

        Args:
            charts: Ordered label entries for each chart. None marks unavailable
                evidence. Keep an eligible zero as a contribution.
            label_average: Average scores, merge statistics, or keep labels.
            batch_reduction: Average charts, merge their statistics, or reduce
                independent terms with the requested denominator.

        Returns:
            The result, including None where no value is defined.

        Raises:
            ValueError: A mode is unknown, or the metric does not define the
                merge or the terms that the mode needs.
        """
        if label_average not in ("macro", "micro", "weighted", None):
            raise ValueError(f"Unknown label_average {label_average!r}")
        if batch_reduction not in (
            "mean",
            "combine_then_score",
            "batchmean",
            "instance_mean",
            "none",
        ):
            raise ValueError(f"Unknown batch_reduction {batch_reduction!r}")
        if batch_reduction in ("batchmean", "instance_mean") or (
            batch_reduction == "none" and self.terms is not None
        ):
            return self._reduce_terms(charts, batch_reduction)
        if batch_reduction == "combine_then_score":
            return self._reduce_pooled(charts, label_average)
        scores = [self._labels(chart, label_average) for chart in charts]
        if batch_reduction == "none":
            return scores
        if label_average is None:
            rows = [score for score in scores if isinstance(score, dict)]
            return {
                label: _average((row.get(label), 1) for row in rows)
                for label in dict.fromkeys(label for row in rows for label in row)
            }
        return _average((score, 1) for score in scores if not isinstance(score, dict))

    def _reduce_pooled(
        self,
        charts: Sequence[Mapping[int, Contribution[T] | None]],
        label_average: LabelAverage,
    ) -> ChartScore[S]:
        """Merge the statistics of all charts before scoring.

        Returns:
            A label mapping or one score.
        """
        if label_average == "micro" and self.merge_labels is not None:
            # Merge the ordered labels within each chart, then the charts.
            rows = [
                self._merge(chart.values(), merge=self.merge_labels) for chart in charts
            ]
            combined = self._merge(rows)
            return None if combined is None else self.score(combined.value)
        labels = dict.fromkeys(label for chart in charts for label in chart)
        return self._labels(
            {
                label: self._merge(chart.get(label) for chart in charts)
                for label in labels
            },
            label_average,
        )

    def _merge(
        self,
        group: Iterable[Contribution[T] | None],
        *,
        merge: Callable[[Sequence[T]], T] | None = None,
    ) -> Contribution[T] | None:
        """Merge present contributions and their truth weights.

        Returns:
            The combined contribution, or None without present contributions.

        Raises:
            ValueError: The metric does not define a merge.
        """
        merge = self.merge if merge is None else merge
        if merge is None:
            raise ValueError("This metric does not define how to merge contributions")
        items = [item for item in group if item is not None]
        if not items:
            return None
        return Contribution(
            merge([item.value for item in items]),
            sum(item.weight for item in items),
        )

    def _labels(
        self, items: Mapping[int, Contribution[T] | None], average: LabelAverage
    ) -> ChartScore[S]:
        """Apply the requested label average to one group of contributions.

        Returns:
            A label mapping or one score.
        """
        if average == "micro":
            combined = self._merge(items.values(), merge=self.merge_labels)
            return None if combined is None else self.score(combined.value)
        scores = {
            label: None if item is None else self.score(item.value)
            for label, item in items.items()
        }
        if average is None:
            return scores
        return _average(
            (scores[label], item.weight if average == "weighted" else 1)
            for label, item in items.items()
            if item is not None
        )

    def _reduce_terms(
        self,
        charts: Sequence[Mapping[int, Contribution[T] | None]],
        reduction: BatchReduction,
    ) -> S | list[S] | None:
        """Reduce only the eligible terms from each chart.

        Returns:
            The terms in chart and label order or their reduced sum.

        Raises:
            ValueError: The metric does not define independent terms.
        """
        if self.terms is None:
            raise ValueError("This metric does not define independent terms")
        terms = [
            term
            for chart in charts
            for item in chart.values()
            if item is not None
            for term in self.terms(item.value)
        ]
        if reduction == "none":
            return terms
        total = _sum(terms)
        divisor = len(charts) if reduction == "batchmean" else len(terms)
        return None if total is None else total / divisor


def _sum[S: MetricScalar](values: Iterable[S]) -> S | None:
    """Add eligible values without changing the backend of array scalars.

    Returns:
        The sum, or None for an empty iterable.
    """
    items = iter(values)
    total = next(items, None)
    if total is not None:
        for value in items:
            total = total + value
    return total


def _average[S: MetricScalar](values: Iterable[tuple[S | None, int]]) -> S | None:
    """Average eligible scores with integer weights.

    Returns:
        The average, or None when no score has positive weight.
    """
    entries = [
        (value, weight) for value, weight in values if value is not None and weight
    ]
    if len(entries) == 1:
        return entries[0][0]
    total = _sum(value * weight for value, weight in entries)
    return None if total is None else total / sum(weight for _, weight in entries)


@runtime_checkable
class ReducedMetric[**P, T, S: MetricScalar](Protocol):
    """A public score with access to its chart statistics for evaluation."""

    @property
    def reducer(self) -> MetricReducer[T, S]: ...

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> MetricResult[S]: ...

    def contributions(
        self, *args: P.args, **kwargs: P.kwargs
    ) -> Mapping[int, Contribution[T] | None]: ...


class MetricDecorator[T, S: MetricScalar](Protocol):
    """Preserve the decorated function's parameters."""

    def __call__[**P](
        self, function: Callable[P, Mapping[int, Contribution[T] | None]], /
    ) -> ReducedMetric[P, T, S]: ...


def with_metric_reductions[T, S: MetricScalar](
    reducer: MetricReducer[T, S],
    *,
    batch_arguments: tuple[str, ...] = (),
) -> MetricDecorator[T, S]:
    """Decorate one chart scorer with typed label and batch options.

    The base function declares keyword options with Unpack and supplies a
    mapping of label contributions for one chart. The wrapper owns all
    reductions and does not pass reduction keywords to the chart scorer.

    Args:
        reducer: Scoring, merge, and optional independent term operations.
        batch_arguments: Other chart-aligned arguments to index with the inputs
            when batch_axis=0. None is passed to every chart.

    Returns:
        A decorator for functions that accept y_true and y_pred.
    """

    def decorate[**P](
        function: Callable[P, Mapping[int, Contribution[T] | None]],
    ) -> ReducedMetric[P, T, S]:
        options = _metric_signature(
            function, reducer.score, independent=reducer.terms is not None
        )

        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> MetricResult[S]:
            bound = options.bind(*args, **kwargs)
            axis = bound.arguments.pop("batch_axis", None)
            default = options.parameters["batch_reduction"].default
            reduction = bound.arguments.pop("batch_reduction", default)
            average = bound.arguments.pop("label_average", "macro")
            if axis is None:
                if reduction == "none" and reducer.terms is None:
                    reduction = "mean"
                charts = [function(*bound.args, **bound.kwargs)]
            elif axis == 0:
                names = ("y_true", "y_pred", *batch_arguments)
                charts = _batch_charts(function, bound, names)
            else:
                raise ValueError("batch_axis must be None or 0")
            return reducer.reduce(
                charts, label_average=average, batch_reduction=reduction
            )

        wrapped.__annotations__ = {
            name: parameter.annotation
            for name, parameter in options.parameters.items()
            if parameter.annotation is not Parameter.empty
        }
        wrapped.__annotations__["return"] = options.return_annotation
        vars(wrapped).update(
            __signature__=options, reducer=reducer, contributions=function
        )
        # The protocol check narrows the function to its public type.
        if not isinstance(wrapped, ReducedMetric):
            raise TypeError(f"{function.__name__} lacks the metric hooks")
        return wrapped

    return decorate


def _metric_signature[**P, T](
    function: Callable[P, object],
    score: Callable[[T], object],
    *,
    independent: bool,
) -> Signature:
    """Expand the reduction keyword options once when the metric is defined.

    Returns:
        A signature with explicit keyword-only reduction defaults.

    Raises:
        TypeError: The function does not unpack the reduction options.
    """
    original = signature(function, eval_str=True)
    *parameters, extra = original.parameters.values()
    arguments = get_args(extra.annotation)
    if extra.kind != Parameter.VAR_KEYWORD or arguments not in (
        (BatchReductionOptions,),
        (ReductionOptions,),
    ):
        raise TypeError(
            "Declare metric reductions with Unpack of the reduction options"
        )
    (options,) = arguments
    defaults = {
        "batch_axis": None,
        "label_average": "macro",
        "batch_reduction": "batchmean" if independent else "mean",
    }
    return original.replace(
        parameters=[
            *parameters,
            *(
                Parameter(
                    name,
                    Parameter.KEYWORD_ONLY,
                    annotation=annotation,
                    default=defaults[name],
                )
                for name, annotation in options.__annotations__.items()
            ),
        ],
        return_annotation=MetricResult.__getitem__(
            signature(score, eval_str=True).return_annotation
        ),
    )


def _batch_charts[**P, T](
    score: Callable[P, T], bound: BoundArguments, names: tuple[str, ...]
) -> list[T]:
    """Score stacked or ragged charts and their aligned arguments.

    Returns:
        One contribution mapping for each chart, in input order.

    Raises:
        ValueError: An input has no chart axis, or the chart counts differ.
    """
    stacked: dict[str, Array | Sequence[object]] = {}
    sizes: set[int] = set()
    for name in names:
        value = bound.arguments.get(name)
        if value is None:
            continue
        if isinstance(value, Array) and value.shape:
            sizes.add(value.shape[0])
        elif isinstance(value, Sequence):
            sizes.add(len(value))
        else:
            raise ValueError("Batched inputs need a leading chart axis")
        stacked[name] = value
    if len(sizes) != 1:
        raise ValueError("Batched inputs must have the same chart count")
    charts = []
    for row in range(sizes.pop()):
        chart = {name: values[row] for name, values in stacked.items()}
        first, truth = stacked["y_true"][0], chart["y_true"]
        if isinstance(first, Array) and isinstance(truth, Array):
            aligned_arrays(first, truth)
        one = bound.signature.bind(**(bound.arguments | chart))
        charts.append(score(*one.args, **one.kwargs))
    return charts
