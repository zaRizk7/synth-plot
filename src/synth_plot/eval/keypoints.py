"""Measure landmark distance and score keypoints matched once per chart."""

from collections.abc import Sequence
from math import hypot, isfinite
from typing import Unpack

import numpy as np
from msgspec import Struct

from ..sample.types import ImagePoint
from ..utils.assignment import assign_greedy
from ..utils.assignment.types import Match
from ..utils.boxes import check_xyxy
from ..utils.geometry import pairwise_distances, point_distances
from ..utils.statistics import Contribution, MetricReducer, with_metric_reductions
from ..utils.types import (
    Array,
    ReductionOptions,
    aligned_arrays,
    array_of,
    floating_dtype,
)
from . import types
from .dense import error_contributions, mean_absolute_error
from .inputs import KeypointPrediction, check_keypoints, intersect_valid
from .matching import Counts, ErrorCount
from .settings import metrics_settings


def landmark_distance(y_true: ImagePoint, y_pred: ImagePoint) -> float:
    """Measure the Euclidean distance between two landmarks.

    Args:
        y_true: Ground-truth location in (x, y) order on the image.
        y_pred: Predicted location on the same image grid.

    Returns:
        The distance in pixels.
    """
    return float(np.linalg.norm(np.subtract(y_true, y_pred)))


class KeypointMatches(Struct, frozen=True):
    """One matching of the visible keypoints of a chart."""

    truth: types._KeypointSlots
    prediction: types._KeypointSlots
    matches: types._KeypointPairs
    offsets: types._KeypointOffsets

    def counts(self) -> dict[int, Contribution[Counts]]:
        """Count the keypoints and matches of each kind.

        Returns:
            The counts by kind, weighted by the truth keypoints.
        """
        slots = [*self.truth.values(), *self.prediction.values()]
        result = {}
        for label in sorted({kind for kind, _ in slots}):
            actual = sum(kind == label for kind, _ in self.truth.values())
            predicted = sum(kind == label for kind, _ in self.prediction.values())
            matched = sum(self.truth[i][0] == label for i, _, _ in self.matches)
            result[label] = Contribution(Counts(actual, predicted, matched), actual)
        return result

    def distance_errors(
        self, plot_box: object | None = None
    ) -> dict[int, Contribution[ErrorCount]]:
        """Sum the distances of the matched keypoints of each truth kind.

        Args:
            plot_box: One `xyxy` plot box. It reports the distances as fractions
                of its spans along x and y.

        Returns:
            The distance sum and match count by truth kind.
        """
        xp, offsets = array_of(self.offsets)
        if plot_box is not None:
            offsets = offsets / _plot_extent(offsets, plot_box)
        distances = point_distances(xp, xp.zeros_like(offsets), offsets)
        kinds = [self.truth[i][0] for i, _, _ in self.matches]
        return error_contributions(
            xp,
            distances,
            xp.asarray(kinds, dtype=xp.int64, device=offsets.device),
            sorted({kind for kind, _ in self.truth.values()}),
        )


def _eligible_points(record: object) -> tuple[Array, dict[int, tuple[int, int]]]:
    """Read the visible keypoints with their kinds and series.

    Returns:
        The visible points in slot order, and the kind and series of each of
        their slots. An omitted kind is 1 and an omitted series is -1.

    Raises:
        TypeError: The input is not a keypoint record.
        ValueError: An array is invalid or a visible point is not finite.
    """
    if not isinstance(record, KeypointPrediction):
        raise TypeError("Expected KeypointPrediction records")
    points = check_keypoints(record)
    xp, _ = array_of(points)
    flags = intersect_valid(record.valid, record.visible)
    eligible = None if flags is None else array_of(flags)[1]
    slots = [i for i in range(points.shape[0]) if eligible is None or bool(eligible[i])]
    visible = xp.take(
        points, xp.asarray(slots, dtype=xp.int64, device=points.device), axis=0
    )
    if not bool(xp.all(xp.isfinite(visible))):
        raise ValueError("Eligible keypoints must be finite")
    kinds = None if record.kind is None else array_of(record.kind)[1]
    series = None if record.series is None else array_of(record.series)[1]
    return visible, {
        i: (
            1 if kinds is None else int(kinds[i]),
            -1 if series is None else int(series[i]),
        )
        for i in slots
    }


def _same_series(
    truth: int, prediction: int, pairs: set[tuple[int, int]] | None
) -> bool:
    """Compare series slots, through the series pairs when both points have one.

    Returns:
        Whether the two keypoints can match.
    """
    if pairs is None or truth < 0 or prediction < 0:
        return truth == prediction
    return (truth, prediction) in pairs


def _assign_points(
    first: Array, second: Array, comparable: list[bool], max_distance: float
) -> tuple[list[Match], Array]:
    """Pair comparable points by increasing distance within the limit.

    Returns:
        The row, column, and distance of each pair, and the offsets from the
        first to the second point of each pair.
    """
    xp, _, _ = aligned_arrays(first, second)
    dtype = floating_dtype(xp, first, second)
    first, second = xp.astype(first, dtype), xp.astype(second, dtype)
    distances = pairwise_distances(first, second)
    allowed = xp.asarray(comparable, dtype=xp.bool, device=first.device)
    eligible = xp.reshape(allowed, distances.shape) & (distances <= max_distance)
    assigned = assign_greedy(-distances, eligible)
    rows, columns = (
        xp.asarray(
            [pair[side] for pair in assigned], dtype=xp.int64, device=first.device
        )
        for side in (0, 1)
    )
    offsets = xp.take(second, columns, axis=0) - xp.take(first, rows, axis=0)
    return [(i, j, -score) for i, j, score in assigned], offsets


def match_keypoints(
    y_true: object,
    y_pred: object,
    *,
    max_distance: float,
    series_pairs: Sequence[tuple[int, int]] | None = None,
) -> KeypointMatches:
    """Match visible keypoints of one kind and series by increasing distance.

    Args:
        y_true: Truth keypoints.
        y_pred: Predicted keypoints in the same frame.
        max_distance: Inclusive match distance in input units.
        series_pairs: True and predicted series slots that can match. None
            matches equal series slots. Points without a series match each
            other.

    Returns:
        The eligible slots, matched pairs, and matched offsets.

    Raises:
        TypeError: An input is not a keypoint record.
        ValueError: The distance or a record is invalid.
    """
    if not isfinite(max_distance) or max_distance < 0:
        raise ValueError("Distance must be finite and nonnegative")
    first, truth = _eligible_points(y_true)
    second, prediction = _eligible_points(y_pred)
    pairs = None if series_pairs is None else set(series_pairs)
    comparable = [
        kind == other and _same_series(series, paired, pairs)
        for kind, series in truth.values()
        for other, paired in prediction.values()
    ]
    assigned, offsets = _assign_points(first, second, comparable, max_distance)
    slots, paired_slots = list(truth), list(prediction)
    matches = [(slots[i], paired_slots[j], distance) for i, j, distance in assigned]
    return KeypointMatches(truth, prediction, matches, offsets)


@with_metric_reductions(MetricReducer(Counts.precision, Counts.merge))
def keypoint_precision_score(
    y_true: object,
    y_pred: object,
    *,
    max_distance: float,
    series_pairs: Sequence[tuple[int, int]] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Counts]]:
    """Score the matched fraction of the visible predicted keypoints.

    Returns:
        The precision by kind.
    """
    return match_keypoints(
        y_true, y_pred, max_distance=max_distance, series_pairs=series_pairs
    ).counts()


@with_metric_reductions(MetricReducer(Counts.recall, Counts.merge))
def keypoint_recall_score(
    y_true: object,
    y_pred: object,
    *,
    max_distance: float,
    series_pairs: Sequence[tuple[int, int]] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Counts]]:
    """Score the matched fraction of the visible truth keypoints.

    Returns:
        The recall by kind.
    """
    return match_keypoints(
        y_true, y_pred, max_distance=max_distance, series_pairs=series_pairs
    ).counts()


def _plot_extent(points: Array, plot_box: object) -> Array:
    """Measure the plot spans in the frame and on the device of the points.

    Returns:
        The width and height.

    Raises:
        ValueError: The plot box is not one valid `xyxy` box.
    """
    xp, _, box = aligned_arrays(points, plot_box)
    if box.shape != (4,):
        raise ValueError("Plot box must have shape (4,)")
    check_xyxy(xp, box)
    return box[2:] - box[:2]


@with_metric_reductions(mean_absolute_error.reducer, batch_arguments=("plot_box",))
def keypoint_mean_distance(
    y_true: object,
    y_pred: object,
    *,
    max_distance: float,
    series_pairs: Sequence[tuple[int, int]] | None = None,
    plot_box: object | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[ErrorCount]]:
    """Measure the mean distance of the matched keypoints.

    Match in input units. With a plot box, report the distances as fractions of
    the plot spans along x and y.

    Returns:
        The distance by truth kind.
    """
    return match_keypoints(
        y_true, y_pred, max_distance=max_distance, series_pairs=series_pairs
    ).distance_errors(plot_box)


def _pck(counts: Counts) -> float | None:
    """Score only charts with truth keypoints.

    Returns:
        The matched fraction of the truth, or None without truth.
    """
    return counts.matches / counts.truth if counts.truth else None


@with_metric_reductions(
    MetricReducer(_pck, Counts.merge), batch_arguments=("plot_box",)
)
def pck_score(
    y_true: KeypointPrediction[object] | Sequence[KeypointPrediction[object]],
    y_pred: KeypointPrediction[object] | Sequence[KeypointPrediction[object]],
    *,
    plot_box: object,
    fraction: float | None = None,
    series_pairs: Sequence[tuple[int, int]] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Counts]]:
    """Score the truth keypoints found within a fraction of the plot diagonal.

    Returns:
        The fraction of correct keypoints by kind.

    Raises:
        TypeError: An input is not a keypoint record.
        ValueError: The fraction or the plot box is invalid.
    """
    if fraction is None:
        fraction = metrics_settings().keypoint_diagonal_fraction
    if not isfinite(fraction) or fraction < 0:
        raise ValueError("Expected a nonnegative finite fraction")
    if not isinstance(y_true, KeypointPrediction):
        raise TypeError("Expected KeypointPrediction records")
    extent = _plot_extent(array_of(y_true.keypoints)[1], plot_box)
    limit = hypot(fraction * float(extent[0]), fraction * float(extent[1]))
    return match_keypoints(
        y_true, y_pred, max_distance=limit, series_pairs=series_pairs
    ).counts()
