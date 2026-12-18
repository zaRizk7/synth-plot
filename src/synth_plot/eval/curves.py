"""Score paired paths, series detections, and breaks in a common frame."""

from collections.abc import Callable, Sequence
from math import isfinite
from typing import Unpack

import numpy as np
from msgspec import Struct

from ..sample.types import Points
from ..utils import geometry
from ..utils.assignment import assign_greedy
from ..utils.assignment.types import Match
from ..utils.statistics import Contribution, MetricReducer, with_metric_reductions
from ..utils.types import (
    Array,
    ArrayNamespace,
    BatchReductionOptions,
    aligned_arrays,
    array_of,
    floating_dtype,
)
from . import types
from .inputs import CurvePrediction, check_curves
from .matching import Counts, Evidence, Ranked, rank_detections
from .settings import metrics_settings


class Curve(Struct, frozen=True):
    """Finite path points with the link and break evidence of adjacent pairs."""

    points: types._PathPoints
    links: types._PathLinks
    breaks: types._PathBreaks


def as_curve(
    points: object, links: object | None = None, *, valid: Array | None = None
) -> Curve:
    """Bind links to raw points, or reuse a prepared path.

    Args:
        points: (N, 2) points in x-y order, or a prepared path.
        links: One Boolean flag per adjacent pair of raw points.
        valid: Boolean eligibility of each raw point.

    Returns:
        The eligible points. A skipped neighbor gives no segment and no break.

    Raises:
        ValueError: The points or links are invalid, or a path already has links.
    """
    if isinstance(points, Curve):
        if links is not None:
            raise ValueError("A Curve already specifies its links")
        return points
    xp, values = array_of(points)
    if len(values.shape) != 2 or values.shape[-1] != 2:
        raise ValueError("Curve points must have shape (N, 2)")
    edges = None
    if links is not None:
        _, _, edges = aligned_arrays(values, links)
        if edges.shape != (max(0, values.shape[0] - 1),) or not xp.isdtype(
            edges.dtype, "bool"
        ):
            raise ValueError("Expected one Boolean link per adjacent pair")
    breaks = None if edges is None else ~edges
    if valid is not None:
        values = values[valid]
        if edges is not None:
            # The last retained vertex has no outgoing edge.
            count = max(values.shape[0] - 1, 0)
            eligible = valid[1:][valid[:-1]][:count]
            known = edges[valid[:-1]][:count]
            edges, breaks = eligible & known, eligible & ~known
    if not xp.isdtype(values.dtype, ("integral", "real floating")) or not bool(
        xp.all(xp.isfinite(values))
    ):
        raise ValueError("Curve points must contain finite real coordinates")
    return Curve(values, edges, breaks)


def _record_slots(record: CurvePrediction[object]) -> list[Curve | None]:
    """Drop absent series and invalid vertices of one record.

    Returns:
        One curve or None per original series slot.
    """
    points, valid, present, links = check_curves(record)
    if links is not None and not links.shape[1]:
        links = None
    return [
        None
        if present is not None and not bool(present[i])
        else as_curve(
            points[i],
            None if links is None else links[i],
            valid=None if valid is None else valid[i],
        )
        for i in range(points.shape[0])
    ]


def curve_slots(values: object) -> list[Curve | None]:
    """Resolve a source record, a stack, or a ragged sequence in slot order.

    Returns:
        Paths for scored slots. Padding and empty paths have value None.

    Raises:
        TypeError: The values are not a supported curve collection.
    """
    if isinstance(values, Array):
        values = CurvePrediction(values)
    if isinstance(values, CurvePrediction):
        slots = _record_slots(values)
    elif isinstance(values, Sequence):
        slots = [None if value is None else as_curve(value) for value in values]
    else:
        raise TypeError("Expected a curve record, series stack or sequence of paths")
    return [
        path if path is not None and path.points.shape[0] else None for path in slots
    ]


def present_curves(slots: Sequence[Curve | None]) -> dict[int, Curve]:
    """Index prepared paths by their original slot.

    Returns:
        Eligible paths in slot order.
    """
    return {index: path for index, path in enumerate(slots) if path is not None}


def _paths(left: Curve, right: Curve) -> tuple[ArrayNamespace, Array, Array]:
    """Align two paths without changing their array namespace or device.

    Returns:
        The namespace and both point arrays in a common floating dtype.
    """
    xp, a, b = aligned_arrays(left.points, right.points)
    dtype = floating_dtype(xp, a, b)
    return xp, xp.astype(a, dtype), xp.astype(b, dtype)


def _vertex_steps(xp: ArrayNamespace, points: Array, links: Array | None) -> Array:
    """Pair each vertex with its outgoing step, zero for an open end.

    Returns:
        Segments as (x, y, dx, dy) rows.
    """
    steps = xp.zeros_like(points)
    if links is not None:
        steps[:-1] = xp.where(links[:, None], points[1:] - points[:-1], 0)
    return xp.concat((points, steps), axis=1)


def _percentile(xp: ArrayNamespace, values: Array, percentile: float) -> Array:
    """Interpolate linearly between the neighboring ranks on the input device.

    Returns:
        The value at the percentile.
    """
    ordered = xp.sort(values)
    rank = percentile / 100 * (values.shape[0] - 1)
    lower = int(rank)
    upper = min(lower + 1, values.shape[0] - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


class Nearest(Struct, frozen=True):
    """Nearest distances in both directions for one matched curve pair."""

    forward: types._NearestDistances
    backward: types._NearestDistances
    percentile: types._Percentile

    def score(self) -> Array:
        """Score the pair distance.

        Returns:
            The Chamfer mean, or the greater directed percentile.
        """
        if self.percentile is None:
            return geometry.directed_mean((self.forward, self.backward))
        xp, _ = array_of(self.forward)
        return xp.maximum(
            _percentile(xp, self.forward, self.percentile),
            _percentile(xp, self.backward, self.percentile),
        )

    @staticmethod
    def merge(values: Sequence["Nearest"]) -> "Nearest":
        """Pool distances that were measured within each chart.

        Returns:
            Both directed samples with the common percentile setting.
        """
        xp, _ = array_of(values[0].forward)
        return Nearest(
            xp.concat([value.forward for value in values], axis=0),
            xp.concat([value.backward for value in values], axis=0),
            values[0].percentile,
        )


def nearest(
    left: Curve, right: Curve, *, p: float = 2, percentile: float | None = None
) -> Nearest | None:
    """Compare the vertices of each path with the other path.

    Returns:
        Directed distances, or None when either path has no points.

    Raises:
        ValueError: The order p is invalid, or segments need another order.
    """
    xp, a, b = _paths(left, right)
    geometry.validate_order(p)
    if any(
        curve.links is not None and bool(xp.any(curve.links)) for curve in (left, right)
    ):
        if p != 2:
            raise ValueError("Connected segments require Euclidean distance (p=2)")
        distances = geometry.nearest_scores(
            _vertex_steps(xp, a, left.links),
            _vertex_steps(xp, b, right.links),
            lambda x, y: geometry.segment_distances(x[:, None, :], y[None, :, :]),
            reverse_pairwise=lambda x, y: geometry.segment_distances(
                y[None, :, :], x[:, None, :]
            ),
        )
    else:
        distances = geometry.nearest_scores(
            a, b, lambda x, y: geometry.pairwise_distances(x, y, p=p)
        )
    return None if distances is None else Nearest(*distances, percentile)


def curve_distance(y_true: Points, y_pred: Points) -> float:
    """Measure the mean symmetric nearest-point distance between paths.

    Args:
        y_true: Nonempty array of ground-truth points in (x, y) order.
        y_pred: Nonempty array of predicted points in (x, y) order.

    Returns:
        A path distance in image pixels.

    Raises:
        ValueError: A path has no points.
    """
    _, truth, prediction = aligned_arrays(y_true, y_pred)
    distances = geometry.nearest_scores(truth, prediction, geometry.pairwise_distances)
    if distances is None:
        raise ValueError("Expected two nonempty paths")

    # Preserve the report's original NumPy summation order and precision.
    def mean(values: Points) -> float:
        total = 0.0
        for start in range(0, len(values), 128):
            total += float(values[start : start + 128].sum())
        return total / len(values)

    return (mean(np.asarray(distances[0])) + mean(np.asarray(distances[1]))) / 2


_PATH_ARGUMENTS = ("truth_links", "prediction_links")
_DISTANCE = MetricReducer(Nearest.score, Nearest.merge)


def _distance(
    left: Curve, right: Curve, *, p: float, percentile: float | None = None
) -> dict[int, Contribution[Nearest] | None]:
    """Build the distance evidence of one path pair.

    Returns:
        The entry for label 1, weighted by the truth vertices.
    """
    result = nearest(left, right, p=p, percentile=percentile)
    return {1: None if result is None else Contribution(result, left.points.shape[0])}


@with_metric_reductions(_DISTANCE, batch_arguments=_PATH_ARGUMENTS)
def chamfer_distance(
    y_true: object,
    y_pred: object,
    *,
    truth_links: object | None = None,
    prediction_links: object | None = None,
    p: float = 2,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Nearest] | None]:
    """Average directed mean distances between two (N, 2) paths.

    Without links, compare sampled points with the Lp norm. True links join
    adjacent vertices and require Euclidean distance. Each direction samples
    its own vertices and measures to the other path's full linked geometry.

    Returns:
        Mean distance in coordinate units, or None for an empty path.
    """
    return _distance(
        as_curve(y_true, truth_links), as_curve(y_pred, prediction_links), p=p
    )


@with_metric_reductions(_DISTANCE, batch_arguments=_PATH_ARGUMENTS)
def hausdorff_distance(
    y_true: object,
    y_pred: object,
    *,
    percentile: float | None = None,
    truth_links: object | None = None,
    prediction_links: object | None = None,
    p: float = 2,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Nearest] | None]:
    """Take the larger directed percentile with the geometry of chamfer_distance.

    Returns:
        The interpolated distance at percentile 95 by default, or None for
        an empty path. Use 100 for the maximum.

    Raises:
        ValueError: The percentile is outside 0 to 100.
    """
    if percentile is None:
        percentile = metrics_settings().hausdorff_percentile
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be finite and between 0 and 100")
    return _distance(
        as_curve(y_true, truth_links),
        as_curve(y_pred, prediction_links),
        p=p,
        percentile=percentile,
    )


class Domain(Evidence, frozen=True):
    """Absolute error integral and lengths of the shared and individual domains."""

    error: types._DomainError
    shared: types._DomainLength
    truth: types._DomainLength
    prediction: types._DomainLength

    def mean_error(self) -> Array | None:
        """Average the absolute y error over the shared x length.

        Returns:
            The mean error, or None without shared length.
        """
        return self.error / self.shared if bool(self.shared) else None

    def coverage(self) -> Array | None:
        """Measure how much truth length the prediction covers.

        Returns:
            The covered fraction, or None without truth length.
        """
        return self.shared / self.truth if bool(self.truth) else None

    def overextension(self) -> Array | None:
        """Measure how much predicted length is outside the truth.

        Returns:
            The excess fraction, or None without predicted length.
        """
        if not bool(self.prediction):
            return None
        return (self.prediction - self.shared) / self.prediction


def _function_segments(
    xp: ArrayNamespace, points: Array, links: Array | None
) -> tuple[Array, Array]:
    """Sort linked, nonvertical segments by their lower x coordinate.

    Returns:
        Segment starts and ends in increasing x order.

    Raises:
        ValueError: The path is not a function of x.
    """
    ordered = points[xp.argsort(points[:, 0])]
    same = xp.equal(ordered[1:, 0], ordered[:-1, 0])
    if bool(xp.any(same & xp.not_equal(ordered[1:, 1], ordered[:-1, 1]))):
        raise ValueError("Conflicting y values at the same x")
    if links is None:
        return points[:0], points[:0]
    keep = links & xp.not_equal(points[1:, 0], points[:-1, 0])
    a, b = points[:-1][keep], points[1:][keep]
    forward = (a[:, 0] < b[:, 0])[:, None]
    starts, ends = xp.where(forward, a, b), xp.where(forward, b, a)
    order = xp.argsort(starts[:, 0])
    starts, ends = starts[order], ends[order]
    if bool(xp.any(starts[1:, 0] < ends[:-1, 0])):
        raise ValueError("Function segments must have disjoint x interiors")
    return starts, ends


def _intervals(
    xp: ArrayNamespace, points: Array, links: Array | None, edges: Array
) -> tuple[Array, Array, Array]:
    """Interpolate each interval only where one linked segment spans it.

    Returns:
        Support flags and the y values at both interval ends.

    Raises:
        ValueError: A point disagrees with a segment at the same x.
    """
    starts, ends = _function_segments(xp, points, links)
    if not starts.shape[0]:
        return xp.zeros_like(edges[:-1], dtype=xp.bool), edges[:-1], edges[:-1]
    # Make a contiguous search vector for strided coordinate columns.
    lower = xp.concat((starts[:, 0],), axis=0)
    indices = xp.searchsorted(lower, edges, side="right")
    indices = xp.clip(indices, 1, starts.shape[0]) - 1
    a, b = starts[indices], ends[indices]
    span = (a[:, 0] <= edges) & (edges < b[:, 0])
    slope = (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
    y = a[:, 1] + (edges - a[:, 0]) * slope
    # An isolated point inside a linked segment must agree with the segment.
    index = xp.searchsorted(edges, xp.concat((points[:, 0],), axis=0), side="left")
    if bool(xp.any(span[index] & xp.not_equal(y[index], points[:, 1]))):
        raise ValueError("Conflicting y values at the same x")
    end = xp.where(
        xp.equal(edges[1:], b[:-1, 0]),
        b[:-1, 1],
        a[:-1, 1] + (edges[1:] - a[:-1, 0]) * slope[:-1],
    )
    return span[:-1], y[:-1], end


def _mean_absolute(xp: ArrayNamespace, start: Array, end: Array) -> Array:
    """Average the absolute value of lines between two end values.

    A sign change splits an interval into two triangles.

    Returns:
        The mean absolute value of each interval.
    """
    total = xp.abs(start) + xp.abs(end)
    product = start * end
    correction = xp.where(product < 0, product / xp.where(total > 0, total, 1), 0)
    return total / 2 + correction


def domain(truth: Curve, prediction: Curve) -> Domain:
    """Partition both functions at all vertices and integrate absolute error.

    This also measures shared intervals that contain no original truth
    vertices.

    Returns:
        Exact linear integrals in the input coordinate units.
    """
    xp, a, b = _paths(truth, prediction)
    edges = xp.sort(xp.concat((a[:, 0], b[:, 0]), axis=0))
    widths = edges[1:] - edges[:-1]
    support, start, end = _intervals(xp, a, truth.links, edges)
    other_support, other_start, other_end = _intervals(xp, b, prediction.links, edges)
    shared = support & other_support
    error = _mean_absolute(xp, (start - other_start)[shared], (end - other_end)[shared])
    return Domain(
        xp.sum(widths[shared] * error),
        xp.sum(widths[shared]),
        xp.sum(widths[support]),
        xp.sum(widths[other_support]),
    )


def _domain(
    y_true: object,
    y_pred: object,
    truth_links: object | None,
    prediction_links: object | None,
) -> dict[int, Contribution[Domain]]:
    """Build the domain evidence of one path pair.

    Returns:
        The entry for label 1 with unit weight.
    """
    value = domain(as_curve(y_true, truth_links), as_curve(y_pred, prediction_links))
    return {1: Contribution(value, 1)}


@with_metric_reductions(
    MetricReducer(Domain.mean_error, Domain.merge), batch_arguments=_PATH_ARGUMENTS
)
def curve_y_mean_absolute_error(
    y_true: object,
    y_pred: object,
    *,
    truth_links: object | None = None,
    prediction_links: object | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Domain]]:
    """Average absolute y error by length on shared linked intervals.

    Returns:
        The score, or None for zero shared x length. Only true links
        between adjacent (x, y) points contribute length.
    """
    return _domain(y_true, y_pred, truth_links, prediction_links)


@with_metric_reductions(
    MetricReducer(Domain.coverage, Domain.merge), batch_arguments=_PATH_ARGUMENTS
)
def curve_domain_coverage_score(
    y_true: object,
    y_pred: object,
    *,
    truth_links: object | None = None,
    prediction_links: object | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Domain]]:
    """Divide shared x length by true x length.

    Returns:
        The score, or None for zero true x length. Only true links
        between adjacent (x, y) points contribute length.
    """
    return _domain(y_true, y_pred, truth_links, prediction_links)


@with_metric_reductions(
    MetricReducer(Domain.overextension, Domain.merge), batch_arguments=_PATH_ARGUMENTS
)
def curve_domain_overextension_score(
    y_true: object,
    y_pred: object,
    *,
    truth_links: object | None = None,
    prediction_links: object | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Domain]]:
    """Divide excess predicted x length by predicted x length.

    Returns:
        The score, or None for zero predicted x length. Only true links
        between adjacent (x, y) points contribute length.
    """
    return _domain(y_true, y_pred, truth_links, prediction_links)


def _limit(value: float) -> float:
    """Check a match distance or tolerance.

    Returns:
        The value.

    Raises:
        ValueError: The value is negative or not finite.
    """
    if not isfinite(value) or value < 0:
        raise ValueError("Distance limit must be finite and nonnegative")
    return value


class SeriesEvidence(Struct, frozen=True):
    """Eligible series of one chart and their pairwise distances."""

    truth: types._SeriesPaths[Curve]
    prediction: types._SeriesPaths[Curve]
    slot_count: types._SeriesSlotCount
    measured: types._SeriesNearest[Nearest]
    distances: types._SeriesDistances

    def _eligible(self, max_distance: float | None) -> tuple[Array, Array] | None:
        """Apply the inclusive match distance, or its packaged default.

        Returns:
            The distances and the eligibility of each pair, or None when either
            side has no path.
        """
        if max_distance is None:
            max_distance = metrics_settings().series_max_distance
        limit = _limit(max_distance)
        if self.distances is None:
            return None
        return self.distances, self.distances <= limit

    def matches(self, max_distance: float | None = None) -> list[Match]:
        """Pair series by increasing distance within the limit.

        Returns:
            Truth slot, prediction slot, and distance of each pair.
        """
        pairs = self._eligible(max_distance)
        if pairs is None:
            return []
        distances, eligible = pairs
        rows, columns = list(self.truth), list(self.prediction)
        return [
            (rows[i], columns[j], -score)
            for i, j, score in assign_greedy(-distances, eligible)
        ]

    def counts(self, matches: Sequence[Match]) -> dict[int, Contribution[Counts]]:
        """Count the series of an assignment.

        Returns:
            The counts for label 1, weighted by the truth series.
        """
        total = len(self.truth)
        counts = Counts(total, len(self.prediction), len(matches))
        return {1: Contribution(counts, total)}

    def ranked(
        self, scores: object | None, max_distance: float | None = None
    ) -> dict[int, Contribution[Ranked] | None]:
        """Match series in confidence order within the limit.

        Returns:
            Ranked evidence for label 1. It is None when eligible predictions
            have no confidence scores.

        Raises:
            ValueError: The scores do not align with the prediction slots.
        """
        pairs = self._eligible(max_distance)
        total = len(self.truth)
        if scores is None:
            empty = Contribution(Ranked(total, ()), total)
            return {1: None if self.prediction else empty}
        xp, values = array_of(scores)
        if values.shape != (self.slot_count,) or not xp.isdtype(
            values.dtype, ("integral", "real floating")
        ):
            raise ValueError("Expected one real confidence score per series slot")
        candidates: list[Match] = []
        if pairs is not None:
            distances, eligible = pairs
            candidates = [
                (row, column, -float(distances[i, j]))
                for i, row in enumerate(self.truth)
                for j, column in enumerate(self.prediction)
                if eligible[i, j]
            ]
        (ranked,) = rank_detections(total, self.prediction, values, candidates)
        return {1: Contribution(ranked, total)}


def series_evidence(y_true: object, y_pred: object) -> SeriesEvidence:
    """Measure the Chamfer distance of each series pair once.

    Returns:
        The evidence that every series score reads.
    """
    truth = present_curves(curve_slots(y_true))
    slots = curve_slots(y_pred)
    prediction = present_curves(slots)
    measured = {
        (row, column): result
        for row, actual in truth.items()
        for column, predicted in prediction.items()
        if (result := nearest(actual, predicted)) is not None
    }
    distances = None
    if measured:
        xp, _ = array_of(next(iter(truth.values())).points)
        scores = xp.stack([item.score() for item in measured.values()], axis=0)
        distances = xp.reshape(scores, (len(truth), len(prediction)))
    return SeriesEvidence(truth, prediction, len(slots), measured, distances)


def match_series(
    y_true: object, y_pred: object, *, max_distance: float | None = None
) -> list[Match]:
    """Pair curves by increasing symmetric mean distance in a common frame.

    Args:
        y_true: Source CurvePrediction, (S, P, 2) stack or sequence of paths.
        y_pred: Same formats as truth. None slots and empty paths are unused.
        max_distance: Inclusive maximum Chamfer distance in coordinate units.

    Returns:
        Zero-based original truth slot, prediction slot and distance. Ties
        use descending truth slot and then descending prediction slot.
    """
    return series_evidence(y_true, y_pred).matches(max_distance)


def _series_counts(
    y_true: object, y_pred: object, max_distance: float | None
) -> dict[int, Contribution[Counts]]:
    """Match the series of one chart and count them.

    Returns:
        The counts for label 1.
    """
    evidence = series_evidence(y_true, y_pred)
    return evidence.counts(evidence.matches(max_distance))


@with_metric_reductions(MetricReducer(Counts.precision, Counts.merge))
def series_precision_score(
    y_true: object,
    y_pred: object,
    *,
    max_distance: float | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Counts]]:
    """Score series with the geometry and slot rules of match_series.

    Returns:
        For each chart, the matched fraction of predictions. A chart with
        no eligible series on either side has no score.
    """
    return _series_counts(y_true, y_pred, max_distance)


@with_metric_reductions(MetricReducer(Counts.recall, Counts.merge))
def series_recall_score(
    y_true: object,
    y_pred: object,
    *,
    max_distance: float | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Counts]]:
    """Score series with the geometry and slot rules of match_series.

    Returns:
        For each chart, the matched fraction of truth. A chart with
        no eligible series on either side has no score.
    """
    return _series_counts(y_true, y_pred, max_distance)


@with_metric_reductions(MetricReducer(Counts.f1, Counts.merge))
def series_f1_score(
    y_true: object,
    y_pred: object,
    *,
    max_distance: float | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Counts]]:
    """Score series with the geometry and slot rules of match_series.

    Returns:
        For each chart, the harmonic mean of precision and recall. A chart with
        no eligible series on either side has no score.
    """
    return _series_counts(y_true, y_pred, max_distance)


@with_metric_reductions(
    MetricReducer(Ranked.average_precision, Ranked.merge), batch_arguments=("scores",)
)
def series_average_precision_score(
    y_true: object,
    y_pred: object,
    *,
    max_distance: float | None = None,
    scores: object | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Ranked] | None]:
    """Match series in descending confidence order within max_distance.

    Use one score per original prediction slot or the source record's scores.
    Confidence ties retain slot order.

    Returns:
        The 101-point average precision, or None without truth or required
        confidence scores.
    """
    if scores is None and isinstance(y_pred, CurvePrediction):
        scores = y_pred.scores
    return series_evidence(y_true, y_pred).ranked(scores, max_distance)


class _CountScore(Evidence, frozen=True):
    """Sum of chart-local scores and the number of charts."""

    total: types._ScoreTotal
    charts: types._ChartCount

    def mean(self) -> float:
        """Average the chart scores.

        Returns:
            The mean score.
        """
        return self.total / self.charts


_CHART_MEAN = MetricReducer(_CountScore.mean, _CountScore.merge)


def _count_score(
    y_true: object, y_pred: object, score: Callable[[int, int], float]
) -> dict[int, Contribution[_CountScore]]:
    """Score the eligible series counts of one chart.

    Returns:
        The entry for label 1, weighted by the truth series.
    """
    truth = len(present_curves(curve_slots(y_true)))
    prediction = len(present_curves(curve_slots(y_pred)))
    return {1: Contribution(_CountScore(score(truth, prediction), 1), truth)}


@with_metric_reductions(_CHART_MEAN)
def series_count_accuracy_score(
    y_true: object, y_pred: object, **reductions: Unpack[BatchReductionOptions]
) -> dict[int, Contribution[_CountScore]]:
    """Score one for equal series counts and zero otherwise.

    Returns:
        The chart score or its average over the supplied charts.
    """
    return _count_score(y_true, y_pred, lambda n, m: float(n == m))


@with_metric_reductions(_CHART_MEAN)
def series_count_error(
    y_true: object, y_pred: object, **reductions: Unpack[BatchReductionOptions]
) -> dict[int, Contribution[_CountScore]]:
    """Measure the absolute series count error of each chart.

    Returns:
        The chart score or its average over the supplied charts.
    """
    return _count_score(y_true, y_pred, lambda n, m: float(abs(n - m)))


def _break_positions(xp: ArrayNamespace, points: Array, breaks: Array) -> Array:
    """Locate missing links along the path, including gap lengths.

    Returns:
        Arc lengths from the first vertex to each missing link's midpoint.
    """
    lengths = geometry.point_distances(xp, points[:-1], points[1:])
    return (xp.cumulative_sum(lengths, axis=0) - lengths / 2)[breaks]


def break_counts(
    left: Curve, right: Curve, tolerance: float | None
) -> dict[int, Contribution[Counts] | None]:
    """Match break positions from the start of each ordered curve.

    Returns:
        Counts of breaks and matches, or no evidence when links are absent.
    """
    if tolerance is None:
        tolerance = metrics_settings().break_tolerance
    limit = _limit(tolerance)
    if left.breaks is None or right.breaks is None:
        return {1: None}
    xp, a, b = _paths(left, right)
    truth = _break_positions(xp, a, left.breaks)
    prediction = _break_positions(xp, b, right.breaks)
    offsets = xp.abs(truth[:, None] - prediction[None, :])
    matches = assign_greedy(-offsets, offsets <= limit)
    counts = Counts(truth.shape[0], prediction.shape[0], len(matches))
    return {1: Contribution(counts, truth.shape[0])}


@with_metric_reductions(
    MetricReducer(Counts.precision, Counts.merge), batch_arguments=_PATH_ARGUMENTS
)
def break_precision_score(
    y_true: object,
    y_pred: object,
    *,
    truth_links: object | None = None,
    prediction_links: object | None = None,
    tolerance: float | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Counts] | None]:
    """Match gaps once within an inclusive arc-length tolerance.

    Measure from each path's first vertex to each missing link's midpoint,
    including gap lengths. Supply both paths in the same traversal direction.

    Returns:
        For breaks, the matched fraction of predictions. Missing link
        information or no breaks on either side gives None.
    """
    return break_counts(
        as_curve(y_true, truth_links), as_curve(y_pred, prediction_links), tolerance
    )


@with_metric_reductions(
    MetricReducer(Counts.recall, Counts.merge), batch_arguments=_PATH_ARGUMENTS
)
def break_recall_score(
    y_true: object,
    y_pred: object,
    *,
    truth_links: object | None = None,
    prediction_links: object | None = None,
    tolerance: float | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Counts] | None]:
    """Match gaps once within an inclusive arc-length tolerance.

    Measure from each path's first vertex to each missing link's midpoint,
    including gap lengths. Supply both paths in the same traversal direction.

    Returns:
        For breaks, the matched fraction of truth. Missing link
        information or no breaks on either side gives None.
    """
    return break_counts(
        as_curve(y_true, truth_links), as_curve(y_pred, prediction_links), tolerance
    )


@with_metric_reductions(
    MetricReducer(Counts.f1, Counts.merge), batch_arguments=_PATH_ARGUMENTS
)
def break_f1_score(
    y_true: object,
    y_pred: object,
    *,
    truth_links: object | None = None,
    prediction_links: object | None = None,
    tolerance: float | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Counts] | None]:
    """Match gaps once within an inclusive arc-length tolerance.

    Measure from each path's first vertex to each missing link's midpoint,
    including gap lengths. Supply both paths in the same traversal direction.

    Returns:
        For breaks, the harmonic mean of precision and recall. Missing link
        information or no breaks on either side gives None.
    """
    return break_counts(
        as_curve(y_true, truth_links), as_curve(y_pred, prediction_links), tolerance
    )
