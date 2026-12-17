"""Define report records and reduce chart measurements into reports."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from math import isfinite
from statistics import fmean
from typing import Protocol, SupportsFloat

import numpy as np
from msgspec import Struct, field
from msgspec.structs import replace

from ..sample.records import Sample
from ..sample.types import JSON, Array
from ..sampling.keys import SampleKey
from ..utils.assignment.types import Match
from ..utils.statistics import Contribution, MetricReducer
from ..utils.types import BatchReduction, LabelAverage, MetricScalar
from . import axes, curves, dense, keypoints, types
from .matching import localization_pairs, mask_matches
from .reference import ReferenceFailure
from .types import _SeriesPairs

CHART_LABELS = (
    "split",
    "subset",
    "series_count",
    "quality",
    "crossings",
    "occlusion",
    "markers",
    "legend",
    "presentation",
    "scene_case",
)


def _summarize_matches(
    matches: list[Match], true_count: int, predicted_count: int
) -> dict[str, float]:
    """Calculate instance metrics from a completed one-to-one assignment.

    Args:
        matches: Assigned pairs with their IoU scores.
        true_count: Number of ground-truth masks.
        predicted_count: Number of predicted masks.

    Returns:
        Instance precision, recall, and mean matched overlap.
    """
    return {
        "instances/precision": len(matches) / predicted_count
        if predicted_count
        else float(not true_count),
        "instances/recall": len(matches) / true_count
        if true_count
        else float(not predicted_count),
        "instances/matched_iou": average([match[2] for match in matches])
        if matches
        else 0.0,
    }


def evaluate_masks(
    truth: Array, prediction: Array, *, minimum_iou: float = 0.5, optimal: bool = False
) -> dict[str, float]:
    """Report instance precision, recall and matched mask intersection over union.

    Args:
        truth: Ground-truth masks with one plane per instance.
        prediction: Predicted masks on the same grid.
        minimum_iou: Minimum intersection over union for matching masks.
        optimal: Use the SciPy assignment solver when true.

    Returns:
        Scores under `instances/precision`, `instances/recall`, and
        `instances/matched_iou`.
    """
    matches = mask_matches(truth, prediction, minimum_iou=minimum_iou, optimal=optimal)
    return _summarize_matches(matches, len(truth), len(prediction))


def _curve_distance(
    truth: Sample, prediction: Sample, pairs: _SeriesPairs
) -> float | None:
    """Measure path distance for matched series.

    Returns:
        Mean symmetric path distance in pixels, or None without matched paths.
    """
    paths, other_paths = (
        {item.id: item.path_image for item in row.instances if len(item.path_image)}
        for row in (truth, prediction)
    )
    distances = [
        curves.curve_distance(paths[i], other_paths[j])
        for i, j in pairs
        if i in paths and j in other_paths
    ]
    return average(distances) if distances else None


def _landmark_distance(
    truth: Sample, prediction: Sample, pairs: _SeriesPairs
) -> float | None:
    """Measure distance between visible landmarks of the same kind.

    Returns:
        Mean landmark distance in pixels, or None without matched landmarks.
    """
    other_points = {
        (point.instance, point.kind): point.image
        for point in prediction.landmarks or ()
        if point.visible
    }
    targets = dict(pairs)
    distances = [
        keypoints.landmark_distance(point.image, other)
        for point in truth.landmarks or ()
        if point.visible
        and point.instance in targets
        and (other := other_points.get((targets[point.instance], point.kind)))
        is not None
    ]
    return average(distances) if distances else None


def evaluate_sample(
    truth: Sample,
    prediction: Sample,
    *,
    optimal: bool = False,
    series_matches: Sequence[tuple[int, int]] | None = None,
) -> dict[str, JSON]:
    """Compare matching masks, centerlines, point paths, landmarks and axes.

    Args:
        truth: Ground truth for the comparison.
        prediction: Predicted counterpart to the ground truth.
        optimal: Use the SciPy assignment solver when true.
        series_matches: Optional one-to-one pairs of one-based series IDs for
            localization. Otherwise, use amodal mask matches, or shared IDs
            when both samples have the same identity and no amodal pair.

    Returns:
        A JSON dictionary with target-prefixed metric keys. Centerline F1
        uses the configured thin-mask tolerance. Unavailable scores are None.

    Raises:
        ValueError: Compared masks use different grids or series matches are invalid.
    """
    true_masks = truth.maps.get("amodal")
    predicted_masks = prediction.maps.get("amodal")
    metrics: dict[str, JSON] = {}
    matches: list[Match] = []
    if true_masks is not None and predicted_masks is not None:
        matches = mask_matches(true_masks, predicted_masks, optimal=optimal)
        metrics.update(
            _summarize_matches(matches, len(true_masks), len(predicted_masks))
        )
    else:
        metrics.update(
            dict.fromkeys(
                ("instances/precision", "instances/recall", "instances/matched_iou")
            )
        )
        if "binary" in truth.maps and "binary" in prediction.maps:
            metrics["binary/iou"] = dense.foreground_iou(
                truth.maps["binary"], prediction.maps["binary"]
            )
    if "centerline" in truth.maps and "centerline" in prediction.maps:
        metrics["centerline/tolerance_f1"] = report_scalar(
            dense.tolerance_f1_score(
                truth.maps["centerline"].any(axis=0),
                prediction.maps["centerline"].any(axis=0),
            )
        )
    pairs = localization_pairs(truth, prediction, matches, series_matches)
    metrics["points/mean_distance_px"] = _curve_distance(truth, prediction, pairs)
    metrics["landmarks/mean_distance_px"] = _landmark_distance(truth, prediction, pairs)
    observations = [
        item.observations_data
        for item in truth.instances
        if len(item.observations_data)
    ]
    if observations:
        points = np.concatenate(observations)
        metrics["axes/projection_error_px"] = report_scalar(
            axes.axis_projection_error(
                truth.to_image(points), prediction.to_image(points)
            )
        )
    metrics["subset"] = truth.metadata.get("subset")
    return metrics


class ReferenceRow(Struct, frozen=True):
    """Prediction and ceiling from the same dense target and stride."""

    target: types._ReferenceTarget
    stride: types._DenseStride
    version: types._ReferenceVersion
    prediction: types._Scores
    ceiling: types._Scores
    prediction_failures: types._ReferenceFailures[ReferenceFailure] = ()
    ceiling_failures: types._ReferenceFailures[ReferenceFailure] = ()
    prediction_unavailable: types._PredictionUnavailable = None
    ceiling_unavailable: types._CeilingUnavailable = None


class ChartRow(Struct, frozen=True):
    """One chart with fixed source truth and its observations."""

    source: types._PredictionSource
    labels: types._ChartLabels
    observations: types._Observations
    scores: types._Scores
    references: types._ChartReferences[ReferenceRow] = ()


class InstanceRow(Struct, frozen=True):
    """An entity or pair, identified by its original slots on one chart."""

    chart: types._ChartIndex
    source: types._PredictionSource
    target: types._LossTarget
    policy: types._InstancePolicy
    status: types._Status
    truth_id: types._InstanceId = None
    prediction_id: types._InstanceId = None
    kind: types._InstanceKind = None
    truth_series: types._InstanceId = None
    prediction_series: types._InstanceId = None
    confidence: types._InstanceConfidence = None
    truth_geometry: types._EntityGeometry = None
    prediction_geometry: types._EntityGeometry = None
    scores: types._Scores = field(default_factory=dict)
    losses: types._Scores = field(default_factory=dict)


class MetricSummary(Struct, frozen=True):
    """A reduced score, with the chart and independent-term denominators."""

    value: types._Score
    count: types._MetricCount
    unavailable: types._MissingCount
    interval: types._Interval
    terms: types._TermCount = None


class GroupSummary(Struct, frozen=True):
    """Metrics for a group of charts with the same selected labels."""

    labels: types._ChartLabels
    metrics: types._SummaryMetrics[MetricSummary]


class EvaluationReport(Struct, frozen=True):
    """Chart scores, grouped summaries, and optional entity rows."""

    charts: types._ReportCharts[ChartRow]
    summaries: types._ReportGroups[GroupSummary]
    instances: types._ReportInstances[InstanceRow]


class InstanceLossBatch(Struct, frozen=True):
    """Explicit training terms and the pairs that produced them."""

    values: types._LossValues
    pairs: types._LossPairs


def average(values: Sequence[float]) -> float:
    """Average report values with NumPy's pairwise summation.

    Returns:
        The mean.
    """
    return float(np.mean(values))


def report_scalar(value: object) -> float | None:
    """Read an eligible report scalar from its original device.

    Returns:
        The finite value, or None.

    Raises:
        TypeError: The value is not one real scalar.
    """
    if value is None:
        return None
    if not isinstance(value, SupportsFloat):
        raise TypeError("A report score must be a real scalar")
    result = float(value)
    return result if isfinite(result) else None


class ScoredPart(Protocol):
    """Chart statistics of one metric component, with their types hidden."""

    def score(self, label_average: LabelAverage) -> object:
        """Score this chart alone.

        Returns:
            One score or a mapping of label scores.
        """

    def pooled(
        self, parts: Sequence[ScoredPart], label_average: LabelAverage
    ) -> object:
        """Merge the statistics of the parts of several charts, then score.

        Returns:
            One score or a mapping of label scores.
        """


class Part[T, S: MetricScalar](Struct, frozen=True):
    """A metric and its contributions on one chart."""

    reducer: types._PartReducer[T, S]
    values: types._PartValues[T]

    def score(self, label_average: LabelAverage) -> object:
        """Score this chart alone.

        Returns:
            One score or a mapping of label scores.
        """
        return self.reducer.reduce([self.values], label_average=label_average)

    def pooled(
        self, parts: Sequence[ScoredPart], label_average: LabelAverage
    ) -> object:
        """Merge the statistics of the parts of several charts, then score.

        Returns:
            One score or a mapping of label scores.
        """
        return self.reducer.reduce(
            [part.values for part in parts if isinstance(part, Part)],
            label_average=label_average,
            batch_reduction="combine_then_score",
        )


class Measurement(Struct, frozen=True):
    """One chart's scores of a metric, with statistics for pooled reductions."""

    scores: types._MeasurementScores = field(default_factory=dict)
    parts: types._MeasurementParts[ScoredPart] = ()
    terms: types._MeasurementTerms = None


def measured(*parts: ScoredPart, terms: types._MeasurementTerms = None) -> Measurement:
    """Score each component under every label average.

    Returns:
        The mean of the defined component scores, with the components.
    """
    scores: dict[LabelAverage, types._Scores] = {}
    labels: tuple[LabelAverage, ...] = ("macro", "micro", "weighted", None)
    for label_average in labels:
        rows: dict[str, list[float]] = {}
        for part in parts:
            result = part.score(label_average)
            values = result if isinstance(result, dict) else {"": result}
            for key, value in values.items():
                row = rows.setdefault(f"/label:{key}" if key != "" else "", [])
                if (score := report_scalar(value)) is not None:
                    row.append(score)
        scores[label_average] = {
            suffix: fmean(row) if row else None for suffix, row in rows.items()
        }
    return Measurement(scores, parts, terms)


_TERM_REDUCER = MetricReducer(
    lambda terms: fmean(terms) if terms else None,
    lambda rows: tuple(term for row in rows for term in row),
    terms=tuple,
)
_MEAN_REDUCER = MetricReducer[float, float](lambda value: value)


def measured_terms(terms: Sequence[float]) -> Measurement:
    """Score independent terms by their mean.

    Returns:
        The measurement with the terms and their eligible count.
    """
    values = tuple(terms)
    part = Part(_TERM_REDUCER, {1: Contribution(values, len(values))})
    return measured(part, terms=values)


def column_scores(
    columns: Mapping[str, Measurement], label_average: LabelAverage
) -> types._Scores:
    """List the report columns of one label average.

    Returns:
        Scores by metric name and label suffix, in column order.
    """
    return {
        name + suffix: score
        for name, measurement in columns.items()
        for suffix, score in measurement.scores.get(label_average, {"": None}).items()
    }


class MeasuredChart(Struct, frozen=True):
    """Report data and the retained metric state of one chart."""

    row: types._ChartRecord[ChartRow]
    columns: types._ChartColumns[Measurement]
    instances: types._ChartInstances[InstanceRow]


def chart_interval[T](
    charts: Sequence[T],
    statistic: Callable[[Sequence[T]], float | None],
    *,
    seed: str,
    name: str,
    draws: int,
) -> tuple[float, float] | None:
    """Resample equally weighted charts with replacement in a seeded stream.

    Args:
        charts: Values or measurements of the charts.
        statistic: Statistic of one resample, or None if it is undefined.
        seed: Root seed string.
        name: Name of the statistic, which selects the random stream.
        draws: Number of resamples.

    Returns:
        The 95 percent interval, or None without a defined statistic.
    """
    if not charts:
        return None
    rng = SampleKey(seed, "evaluation", 0).rng("bootstrap", name)
    values = [
        value
        for _ in range(draws)
        if (
            value := statistic(
                [charts[i] for i in rng.integers(len(charts), size=len(charts))]
            )
        )
        is not None
    ]
    if not values:
        return None
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def _pooled(
    rows: Sequence[Measurement | None], label_average: LabelAverage, suffix: str
) -> float | None:
    """Merge the statistics of each component before applying the label rule.

    Returns:
        The mean of the defined component scores.
    """
    available = [row.parts for row in rows if row is not None and row.parts]
    scores = []
    for parts in zip(*available, strict=True):
        result = parts[0].pooled(parts, label_average)
        if isinstance(result, dict):
            label = int(suffix.removeprefix("/label:")) if suffix else None
            result = None if label is None else result.get(label)
        if (score := report_scalar(result)) is not None:
            scores.append(score)
    return fmean(scores) if scores else None


def _independent(
    rows: Sequence[Measurement | None], reduction: BatchReduction
) -> float | None:
    """Apply the common independent-term reducer to eligible chart terms.

    Returns:
        The reduced terms, or None without terms.
    """
    terms = [
        {1: Contribution(row.terms, len(row.terms))}
        if row is not None and row.terms is not None
        else {}
        for row in rows
    ]
    return report_scalar(_TERM_REDUCER.reduce(terms, batch_reduction=reduction))


def _summarize_metric(
    rows: Sequence[Measurement | None],
    suffix: str,
    reduction: BatchReduction,
    label_average: LabelAverage,
    *,
    combined: bool,
    seed: str,
    stream: str,
    draws: int,
) -> MetricSummary:
    """Summarize one metric from the chart observations at any retention.

    Returns:
        The value, the chart and term counts, and the bootstrap interval.
    """
    scores = [
        value
        for row in rows
        if row is not None
        if (value := row.scores.get(label_average, {}).get(suffix)) is not None
    ]
    term_count = None
    if any(row is not None and row.terms is not None for row in rows):
        term_count = sum(len(row.terms or ()) for row in rows if row is not None)
    interval = partial(chart_interval, seed=seed, name=stream, draws=draws)
    if reduction == "combine_then_score" and combined:
        eligible = [row for row in rows if row is not None and row.parts]
        pooled = partial(_pooled, label_average=label_average, suffix=suffix)
        value, bounds = pooled(eligible), interval(eligible, pooled)
    elif reduction in ("instance_mean", "batchmean") and term_count is not None:
        independent = partial(_independent, reduction=reduction)
        value, bounds = independent(rows), interval(rows, independent)
    else:
        charts = [{1: Contribution(score, 1)} for score in scores]
        value = report_scalar(_MEAN_REDUCER.reduce(charts))
        bounds = interval(scores, average)
    return MetricSummary(
        value, len(scores), len(rows) - len(scores), bounds, term_count
    )


def _summaries(
    charts: Sequence[MeasuredChart],
    group_by: Sequence[str],
    reduction: BatchReduction,
    label_average: LabelAverage,
    *,
    combined: frozenset[str],
    seed: str,
    draws: int,
) -> tuple[GroupSummary, ...]:
    """Reduce the same chart scores and contributions in each group.

    Returns:
        One summary for each group, in the order of its first chart.
    """
    groups: dict[tuple[str | int | bool | None, ...], list[MeasuredChart]] = {}
    columns: dict[tuple[str, str], None] = {}
    for chart in charts:
        key = tuple(chart.row.labels[label] for label in group_by)
        groups.setdefault(key, []).append(chart)
        for metric, record in chart.columns.items():
            for suffix in record.scores.get(label_average, {"": None}):
                columns[metric, suffix] = None
    if label_average is None:
        labeled = {metric for metric, suffix in columns if suffix}
        columns = {
            (metric, suffix): None
            for metric, suffix in columns
            if suffix or metric not in labeled
        }
    return tuple(
        GroupSummary(
            dict(zip(group_by, key, strict=True)),
            {
                name + suffix: _summarize_metric(
                    [chart.columns.get(name) for chart in members],
                    suffix,
                    reduction,
                    label_average,
                    combined=name in combined,
                    seed=seed,
                    stream=repr((tuple(group_by), key, name, suffix)),
                    draws=draws,
                )
                for name, suffix in columns
            },
        )
        for key, members in groups.items()
    )


def build_report(
    charts: Sequence[MeasuredChart],
    group_by: Sequence[str],
    batch_reduction: BatchReduction,
    label_average: LabelAverage,
    *,
    combined: frozenset[str],
    seed: str,
    draws: int,
) -> EvaluationReport:
    """Return chart rows, grouped scores, and optional retained entities.

    Args:
        charts: Measured charts in update order.
        group_by: Generator label columns used to select groups.
        batch_reduction: Equal chart mean, combined selected contributions,
            or independent-term reduction. "none" returns chart rows
            with no summaries.
        label_average: Macro, micro, truth-weighted, or None for label columns.
        combined: Metric names that keep their contributions.
        seed: Root seed string for the chart bootstrap.
        draws: Number of chart bootstrap resamples.

    Returns:
        The report.

    Raises:
        ValueError: A reduction, label average, or group label is unknown.
    """
    if label_average not in ("macro", "micro", "weighted", None):
        raise ValueError(f"Unknown label_average {label_average!r}")
    reductions = ("mean", "combine_then_score", "instance_mean", "batchmean", "none")
    if batch_reduction not in reductions:
        raise ValueError(f"Unknown batch_reduction {batch_reduction!r}")
    if any(label not in CHART_LABELS for label in group_by):
        raise ValueError(f"Unknown chart group label in {tuple(group_by)!r}")
    rows = tuple(
        replace(chart.row, scores=column_scores(chart.columns, label_average))
        for chart in charts
    )
    summaries: tuple[GroupSummary, ...] = ()
    if batch_reduction != "none":
        summaries = _summaries(
            charts,
            group_by,
            batch_reduction,
            label_average,
            combined=combined,
            seed=seed,
            draws=draws,
        )
    instances = tuple(row for chart in charts for row in chart.instances)
    return EvaluationReport(rows, summaries, instances)
