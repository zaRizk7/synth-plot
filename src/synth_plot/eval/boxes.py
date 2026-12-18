"""Score aligned boxes, box detections, plot corners, and legend links."""

from collections.abc import Iterable, Sequence
from math import isfinite
from typing import Unpack

from ..utils import masks
from ..utils.boxes import check_xyxy, overlaps
from ..utils.geometry import pairwise_distances, point_distances
from ..utils.statistics import Contribution, MetricReducer, with_metric_reductions
from ..utils.types import (
    Array,
    ArrayNamespace,
    BatchReductionOptions,
    ReductionOptions,
    aligned_arrays,
    array_of,
    floating_dtype,
)
from . import matching, types
from .dense import aligned_entries, error_contributions, mean_absolute_error
from .inputs import BoxPrediction, check_boxes, intersect_valid
from .matching import Counts, ErrorCount, Ranked, confidence_order
from .settings import metrics_settings


def _paired_boxes(
    y_true: object, y_pred: object, valid: object | None
) -> tuple[ArrayNamespace, Array, Array, Array | None]:
    """Check aligned `xyxy` boxes and zero the excluded coordinates.

    Returns:
        The namespace, both floating box arrays, and the slot flags or None.

    Raises:
        ValueError: The shapes differ or an eligible box is invalid.
    """
    xp, truth, prediction = aligned_arrays(y_true, y_pred, same_shape=True)
    support = None
    if valid is not None:
        flags = masks.boolean_support(truth, valid)
        support = xp.broadcast_to(flags, truth.shape[:-1])
    check_xyxy(xp, truth, support)
    check_xyxy(xp, prediction, support)
    dtype = floating_dtype(xp, truth, prediction)
    truth, prediction = xp.astype(truth, dtype), xp.astype(prediction, dtype)
    if support is not None:
        # Excluded slots can hold NaN, which would reach the gradient.
        truth = xp.where(support[..., None], truth, 0)
        prediction = xp.where(support[..., None], prediction, 0)
    return xp, truth, prediction, support


def _centers(boxes: Array) -> Array:
    """Locate the centers of `xyxy` boxes.

    Returns:
        The centers in (x, y) order.
    """
    return boxes[..., :2] + (boxes[..., 2:] - boxes[..., :2]) / 2


@with_metric_reductions(
    mean_absolute_error.reducer, batch_arguments=("valid", "truth_labels")
)
def box_center_error(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    truth_labels: object | None = None,
    selected_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[ErrorCount]]:
    """Measure the mean center distance of aligned boxes.

    Returns:
        The distance in input units, reduced by truth label.
    """
    _, truth, prediction, support = _paired_boxes(y_true, y_pred, valid)
    xp, left, right, groups = aligned_entries(
        _centers(truth),
        _centers(prediction),
        valid=support,
        truth_labels=truth_labels,
        vector=True,
    )
    distances = point_distances(xp, left, right)
    return error_contributions(xp, distances, groups, selected_labels)


@with_metric_reductions(
    mean_absolute_error.reducer, batch_arguments=("valid", "truth_labels")
)
def box_iou_score(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    truth_labels: object | None = None,
    selected_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[ErrorCount]]:
    """Score the mean intersection over union of aligned boxes.

    Returns:
        The mean overlap, reduced by truth label.
    """
    xp, truth, prediction, support = _paired_boxes(y_true, y_pred, valid)
    iou, _ = overlaps(xp, truth, prediction)
    iou = iou[...]
    xp, scores, _, groups = aligned_entries(
        iou, iou, valid=support, truth_labels=truth_labels
    )
    return error_contributions(xp, scores, groups, selected_labels)


@with_metric_reductions(mean_absolute_error.reducer)
def plot_area_corner_error(
    y_true: object, y_pred: object, **reductions: Unpack[BatchReductionOptions]
) -> dict[int, Contribution[ErrorCount]]:
    """Measure the mean displacement of the four corners of a plot box.

    Returns:
        The distance in input units.

    Raises:
        ValueError: A box is invalid or does not have shape (4,).
    """
    xp, truth, prediction, _ = _paired_boxes(y_true, y_pred, None)
    if truth.shape != (4,):
        raise ValueError("Plot boxes must have shape (4,)")
    corners = xp.asarray([0, 1, 0, 3, 2, 1, 2, 3], dtype=xp.int64, device=truth.device)
    left, right = (
        xp.reshape(xp.take(box, corners, axis=0), (4, 2)) for box in (truth, prediction)
    )
    distances = point_distances(xp, left, right)
    return error_contributions(xp, distances, None, None)


def box_slots(record: BoxPrediction[object]) -> types._EligibleBoxes:
    """Read the eligible boxes of a detection record.

    Returns:
        The (B, 4) boxes and the class of each slot that is valid and in frame.

    Raises:
        ValueError: The layout, shape, labels, or an eligible box is invalid.
    """
    if record.format != "xyxy":
        raise ValueError("Boxes must use xyxy coordinates")
    boxes = check_boxes(record)
    if len(boxes.shape) != 2:
        raise ValueError("Box detections must have shape (B, 4)")
    if record.labels is None:
        raise ValueError("Box detections require labels")
    xp, labels = array_of(record.labels)
    flags = intersect_valid(record.valid, record.in_frame)
    eligible = None if flags is None else array_of(flags)[1]
    check_xyxy(xp, boxes, eligible)
    return boxes, {
        i: int(labels[i])
        for i in range(boxes.shape[0])
        if eligible is None or bool(eligible[i])
    }


def _common_dtype(
    truth: types._EligibleBoxes, prediction: types._EligibleBoxes
) -> tuple[types._EligibleBoxes, types._EligibleBoxes]:
    """Cast the boxes of both records to one floating dtype.

    Returns:
        Both box arrays with their eligible slots.
    """
    xp, left, right = aligned_arrays(truth[0], prediction[0])
    dtype = floating_dtype(xp, left, right)
    return (
        (xp.astype(left, dtype), truth[1]),
        (xp.astype(right, dtype), prediction[1]),
    )


def _match_limits(
    iou_thresholds: Sequence[float | None],
    tick_labels: Sequence[int],
    tick_tolerance: float | None,
    max_detections: int | None,
) -> tuple[list[float], float]:
    """Apply the packaged match defaults and check the ranking options.

    Returns:
        The IoU thresholds and the tick center tolerance.

    Raises:
        ValueError: A threshold, tolerance, or detection limit is invalid.
    """
    settings = metrics_settings()
    limits = [
        settings.box_iou_thresholds[0] if value is None else value
        for value in iou_thresholds
    ]
    if not all(0 <= value <= 1 for value in limits):
        raise ValueError("IoU threshold must be between zero and one")
    if tick_tolerance is None:
        tick_tolerance = settings.tick_tolerance
    if tick_labels and not (isfinite(tick_tolerance) and tick_tolerance >= 0):
        raise ValueError("Tick labels require a finite nonnegative center tolerance")
    if max_detections is not None and (
        type(max_detections) is not int or max_detections < 0
    ):
        raise ValueError("max_detections must be a nonnegative integer")
    return limits, tick_tolerance


def _confidence(
    prediction: types._EligibleBoxes, scores: object | None, max_detections: int | None
) -> tuple[Array, types._EligibleBoxes]:
    """Read one confidence per box and keep the most confident predictions.

    The limit applies across the labels of the chart.

    Returns:
        The confidence of each slot and the kept predictions. Without scores,
        all confidences are zero, so predictions rank in slot order.

    Raises:
        ValueError: The scores are not one real value per box.
    """
    boxes, slots = prediction
    xp, _ = array_of(boxes)
    if scores is None:
        zeros = xp.zeros(boxes.shape[:1], dtype=boxes.dtype, device=boxes.device)
        return zeros, prediction
    _, _, values = aligned_arrays(boxes, scores)
    if values.shape != boxes.shape[:1] or not xp.isdtype(
        values.dtype, ("integral", "real floating")
    ):
        raise ValueError("Expected one real confidence per box")
    if max_detections is None:
        return values, prediction
    eligible = list(slots)
    kept = xp.asarray(eligible, dtype=xp.int64, device=values.device)
    order, _ = confidence_order([xp.take(values, kept, axis=0)])
    best = [eligible[int(order[i])] for i in range(order.shape[0])][:max_detections]
    return values, (boxes, {slot: slots[slot] for slot in best})


def _rank_label(
    truth: types._EligibleBoxes,
    prediction: types._EligibleBoxes,
    confidence: Array,
    label: int,
    *,
    limits: list[float],
    tick_tolerance: float | None,
) -> list[Contribution[Ranked]]:
    """Compare the boxes of one label once and rank them for each threshold.

    A tick tolerance matches by center distance instead of IoU.

    Returns:
        The ranked matches for each limit, weighted by the truth boxes.
    """
    actual = [i for i, kind in truth[1].items() if kind == label]
    predicted = [j for j, kind in prediction[1].items() if kind == label]
    xp, _ = array_of(confidence)
    rows, columns = (
        xp.take(boxes, xp.asarray(slots, dtype=xp.int64, device=boxes.device), axis=0)
        for boxes, slots in ((truth[0], actual), (prediction[0], predicted))
    )
    if tick_tolerance is None:
        quality, _ = overlaps(xp, rows[:, None, :], columns[None, :, :])
        minimums = limits
    else:
        quality = -pairwise_distances(_centers(rows), _centers(columns))
        minimums = [-tick_tolerance] * len(limits)
    candidates = [
        (i, j, float(quality[row, column]))
        for row, i in enumerate(actual)
        for column, j in enumerate(predicted)
    ]
    ranked = matching.rank_detections(
        len(actual), predicted, confidence, candidates, minimums=minimums
    )
    return [Contribution(value, len(actual)) for value in ranked]


def box_rankings(
    y_true: object,
    y_pred: object,
    *,
    iou_thresholds: Sequence[float | None],
    max_detections: int | None = None,
    selected_labels: Sequence[int] | None = None,
    tick_labels: Sequence[int] = (),
    tick_tolerance: float | None = None,
    require_scores: bool = False,
) -> list[dict[int, Contribution[Ranked] | None]]:
    """Rank the box detections of one chart for a set of IoU thresholds.

    Each label compares its boxes once: by IoU, or by center distance for the
    tick labels.

    Args:
        y_true: Truth boxes with labels.
        y_pred: Predicted boxes with labels and optional confidence. Without
            confidence, predictions rank in slot order.
        iou_thresholds: Minimum IoU of a match, one for each result. None
            selects the first configured threshold.
        max_detections: Keep this many predictions of the chart, by confidence.
        selected_labels: Labels to rank. None ranks all labels of both records.
        tick_labels: Labels that match by center distance.
        tick_tolerance: Maximum center distance of a tick match. None selects
            the packaged default.
        require_scores: Leave every label unavailable when predictions have no
            confidence.

    Returns:
        For each threshold, the ranked matches by label, weighted by the truth.

    Raises:
        TypeError: An input is not a box record.
        ValueError: A record, an option, or a confidence score is invalid.
    """
    if not isinstance(y_true, BoxPrediction) or not isinstance(y_pred, BoxPrediction):
        raise TypeError("Expected BoxPrediction records")
    limits, tick_tolerance = _match_limits(
        iou_thresholds, tick_labels, tick_tolerance, max_detections
    )
    truth, prediction = _common_dtype(box_slots(y_true), box_slots(y_pred))
    labels = (
        sorted({*truth[1].values(), *prediction[1].values()})
        if selected_labels is None
        else list(selected_labels)
    )
    if len(set(labels)) != len(labels):
        raise ValueError("Label IDs must be distinct")
    if require_scores and y_pred.scores is None and prediction[1]:
        return [dict.fromkeys(labels) for _ in limits]
    confidence, prediction = _confidence(prediction, y_pred.scores, max_detections)
    ranked = {
        label: _rank_label(
            truth,
            prediction,
            confidence,
            label,
            limits=limits,
            tick_tolerance=tick_tolerance if label in tick_labels else None,
        )
        for label in labels
    }
    return [{label: ranked[label][k] for label in ranked} for k in range(len(limits))]


@with_metric_reductions(
    MetricReducer(
        Ranked.average_precision, Ranked.merge, merge_labels=Ranked.merge_labels
    )
)
def box_average_precision_score(
    y_true: object,
    y_pred: object,
    *,
    iou_threshold: float | None = None,
    max_detections: int | None = None,
    selected_labels: Sequence[int] | None = None,
    tick_labels: Sequence[int] = (),
    tick_tolerance: float | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Ranked] | None]:
    """Average the 101-point precision of box detections.

    Returns:
        The average precision by label, or None without truth or confidence.
    """
    return box_rankings(
        y_true,
        y_pred,
        iou_thresholds=(iou_threshold,),
        max_detections=max_detections,
        selected_labels=selected_labels,
        tick_labels=tick_labels,
        tick_tolerance=tick_tolerance,
        require_scores=True,
    )[0]


@with_metric_reductions(MetricReducer(Ranked.recall, Ranked.merge))
def box_average_recall_score(
    y_true: object,
    y_pred: object,
    *,
    iou_threshold: float | None = None,
    max_detections: int | None = None,
    selected_labels: Sequence[int] | None = None,
    tick_labels: Sequence[int] = (),
    tick_tolerance: float | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Ranked] | None]:
    """Score the truth fraction that ranked box detections recover.

    Returns:
        The recall by label, or None without truth or confidence.
    """
    return box_rankings(
        y_true,
        y_pred,
        iou_thresholds=(iou_threshold,),
        max_detections=max_detections,
        selected_labels=selected_labels,
        tick_labels=tick_labels,
        tick_tolerance=tick_tolerance,
        require_scores=True,
    )[0]


@with_metric_reductions(MetricReducer(Counts.recall, Counts.merge))
def legend_association_accuracy_score(
    y_true: object,
    y_pred: object,
    *,
    series_pairs: Sequence[tuple[int, int]],
    iou_threshold: float | None = None,
    selected_labels: Sequence[int] | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Counts] | None]:
    """Score the matched legend boxes that link to the correct series.

    Pass predicted series links at true box coordinates to score the box
    oracle. Only matched boxes with a truth series count.

    Returns:
        The correct fraction, or None without series links or counted boxes.

    Raises:
        TypeError: An input is not a box record.
    """
    if not isinstance(y_true, BoxPrediction) or not isinstance(y_pred, BoxPrediction):
        raise TypeError("Expected BoxPrediction records")
    if y_true.series is None or y_pred.series is None:
        return {1: None}
    (rows,) = box_rankings(
        y_true,
        y_pred,
        iou_thresholds=(iou_threshold,),
        selected_labels=selected_labels,
    )
    return legend_counts(rows.values(), y_true.series, y_pred.series, series_pairs)


def legend_counts(
    rankings: Iterable[Contribution[Ranked] | None],
    truth_series: object,
    prediction_series: object,
    series_pairs: Sequence[tuple[int, int]],
) -> dict[int, Contribution[Counts] | None]:
    """Count the correct series links of ranked legend box matches.

    Args:
        rankings: Ranked matches of each legend label.
        truth_series: Series slot of each truth box.
        prediction_series: Series slot of each predicted box.
        series_pairs: Matched truth and prediction series slots.

    Returns:
        The counts for label 1, or None without counted boxes.
    """
    _, truth = array_of(truth_series)
    _, predicted = array_of(prediction_series)
    links = [
        (int(truth[item.match]), int(predicted[item.slot]))
        for row in rankings
        if row is not None
        for item in row.value.detections
        if item.match is not None
    ]
    counted = [link for link in links if link[0] >= 0]
    if not counted:
        return {1: None}
    accepted = set(series_pairs)
    correct = sum(link in accepted for link in counted)
    total = len(counted)
    return {1: Contribution(Counts(total, total, correct), total)}
