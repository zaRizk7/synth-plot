"""Match true and predicted chart series and pool their match statistics."""

from collections.abc import Collection, Iterable, Sequence
from functools import reduce
from math import inf, isfinite
from operator import add
from typing import Self

import numpy as np
from msgspec import Struct
from msgspec.structs import astuple

from ..sample.records import Sample
from ..sample.types import Array as ImageArray
from ..utils.assignment import assign_pairs
from ..utils.assignment.types import Match
from ..utils.masks import mask_iou
from ..utils.types import Array, array_of
from . import types
from .types import _SeriesPairs


class Evidence(Struct, frozen=True):
    """Statistics whose fields add across labels and charts."""

    @classmethod
    def merge(cls, values: Sequence[Self]) -> Self:
        """Add each field over the records.

        Returns:
            The pooled record.
        """
        columns = zip(*map(astuple, values), strict=True)
        return cls(*(reduce(add, column) for column in columns))


class Counts(Evidence, frozen=True):
    """Detection counts after one-to-one matching."""

    truth: types._TruthCount
    prediction: types._PredictionCount
    matches: types._MatchCount

    def precision(self) -> float | None:
        """Score the matched fraction of the predictions.

        Returns:
            The fraction, zero for misses only, or None without detections.
        """
        return self.matches / self.prediction if self.prediction else self.f1()

    def recall(self) -> float | None:
        """Score the matched fraction of the truth.

        Returns:
            The fraction, zero for extras only, or None without detections.
        """
        return self.matches / self.truth if self.truth else self.f1()

    def f1(self) -> float | None:
        """Score detection F1.

        Returns:
            F1, or None without detections on either side.
        """
        total = self.truth + self.prediction
        return 2 * self.matches / total if total else None


class ErrorCount(Evidence, frozen=True):
    """Sum and count of eligible errors in one chart and label."""

    total: types._ErrorTotal
    size: types._ErrorSize

    def mean(self) -> Array | None:
        """Average the errors.

        Returns:
            The mean error, or None without eligible entries.
        """
        return self.total / self.size if self.size else None


def confidence_order(scores: Sequence[Array]) -> tuple[Array, Array]:
    """Rank the confidence scores of one or more blocks from high to low.

    Integer and float64 scores rank in float64, and other scores in float32.
    MPS has no float64, so its scores rank in float32. Equal scores keep
    their input order.

    Returns:
        The positions in rank order and the scores in that order.
    """
    xp, first = array_of(scores[0])
    wide = any(
        block.dtype == xp.float64 or not xp.isdtype(block.dtype, "real floating")
        for block in scores
    )
    mps = getattr(first.device, "type", None) == "mps"
    dtype = xp.float64 if wide and not mps else xp.float32
    values = xp.concat([xp.astype(block, dtype) for block in scores], axis=0)
    order = xp.argsort(values, descending=True)
    return order, values[order]


class Detection(Struct, frozen=True):
    """One ranked prediction and its match result."""

    score: types._DetectionScore
    slot: types._DetectionSlot
    match: types._DetectionMatch


class Ranked(Evidence, frozen=True):
    """Truth count and chart-local matches of the ranked predictions."""

    truth: types._TruthCount
    detections: types._Detections[Detection]

    @classmethod
    def merge_labels(cls, values: Sequence[Self]) -> Self:
        """Pool the labels of one chart.

        Returns:
            The pooled record with its detections in slot order, so that equal
            scores of different labels keep their input order.
        """
        pooled = cls.merge(values)
        ordered = sorted(pooled.detections, key=lambda item: item.slot)
        return cls(pooled.truth, tuple(ordered))

    def recall(self) -> float | None:
        """Score the matched fraction of the truth.

        Returns:
            The fraction, or None without truth.
        """
        hits = sum(item.match is not None for item in self.detections)
        return hits / self.truth if self.truth else None

    def average_precision(self) -> float | None:
        """Average the precision envelope at 101 recall points.

        Returns:
            Average precision, or None without truth.
        """
        if not self.truth:
            return None
        ranked = sorted(self.detections, key=lambda item: item.score, reverse=True)
        hits = 0
        precision = [0.0] * (self.truth + 1)
        for rank, detection in enumerate(ranked, 1):
            if detection.match is not None:
                hits += 1
                precision[hits] = hits / rank
        for index in reversed(range(self.truth)):
            precision[index] = max(precision[index], precision[index + 1])
        # Point `step` needs ceil(step * truth / 100) hits.
        points = (precision[(step * self.truth + 99) // 100] for step in range(101))
        return sum(points) / 101


def rank_detections(
    truth: int,
    slots: Collection[int],
    confidence: Array,
    candidates: Iterable[Match],
    *,
    minimums: Sequence[float] = (-inf,),
) -> tuple[Ranked, ...]:
    """Match predictions in confidence order to their best unused truth.

    Args:
        truth: Number of eligible truth instances.
        slots: Original slots of the eligible predictions.
        confidence: One score per original slot. Other slots have no effect.
        candidates: Truth slot, prediction slot, and quality of each comparable
            pair. Larger quality is better. Ties prefer the larger truth slot.
        minimums: Lowest quality of a match, one for each requested result.

    Returns:
        For each minimum, the detections in rank order. Equal scores keep the
        slot order.

    Raises:
        ValueError: A confidence score is not finite.
    """
    choices: dict[int, list[tuple[float, int]]] = {}
    for row, column, quality in candidates:
        choices.setdefault(column, []).append((quality, row))
    for options in choices.values():
        options.sort(reverse=True)
    order, values = confidence_order([confidence])
    ranked = [
        (slot, float(values[position]))
        for position in range(order.shape[0])
        if (slot := int(order[position])) in slots
    ]
    if not all(isfinite(score) for _, score in ranked):
        raise ValueError("Confidence scores must be finite")
    results = []
    for minimum in minimums:
        used: set[int] = set()
        detections = []
        for slot, score in ranked:
            options = choices.get(slot, [])
            free = (row for q, row in options if q >= minimum and row not in used)
            match = next(free, None)
            if match is not None:
                used.add(match)
            detections.append(Detection(score, slot, match))
        results.append(Ranked(truth, tuple(detections)))
    return tuple(results)


def mask_matches(
    truth: ImageArray,
    prediction: ImageArray,
    *,
    minimum_iou: float = 0.5,
    optimal: bool = False,
) -> list[Match]:
    """Match each true and predicted instance at most once.

    Args:
        truth: Ground-truth masks with one plane per instance.
        prediction: Predicted masks on the same grid.
        minimum_iou: Minimum intersection over union for matching masks.
        optimal: Use the SciPy assignment solver when true.

    Returns:
        Tuples of (ground truth ID, predicted ID, intersection over union).

    Raises:
        ValueError: The masks do not align or the threshold is outside the valid
            range.
        ImportError: Optimal matching was requested without SciPy.
    """
    if (
        truth.ndim != 3
        or prediction.ndim != 3
        or truth.shape[1:] != prediction.shape[1:]
    ):
        raise ValueError("Instance masks must have matching height and width")
    if not 0 < minimum_iou <= 1:
        raise ValueError("Minimum IoU must be greater than zero and at most one")
    true = truth.astype(bool)
    predicted = prediction.astype(bool)
    scores = np.zeros((len(true), len(predicted)))
    for row, left in enumerate(true):
        for col, right in enumerate(predicted):
            if left.any() and right.any():
                scores[row, col] = mask_iou(left, right)
    return assign_pairs(scores, scores >= minimum_iou, optimal=optimal)


def localization_pairs(
    truth: Sample,
    prediction: Sample,
    masks: list[Match],
    explicit: _SeriesPairs | None,
) -> _SeriesPairs:
    """Resolve one-based series pairs for localization metrics.

    Returns:
        Ordered pairs of true and predicted series IDs.

    Raises:
        ValueError: An explicit pair is unknown or the pairing is not one-to-one.
    """
    left = {item.id for item in truth.instances}
    left.update(point.instance for point in truth.landmarks or ())
    right = {item.id for item in prediction.instances}
    right.update(point.instance for point in prediction.landmarks or ())
    if explicit is not None:
        first = {i for i, _ in explicit}
        second = {j for _, j in explicit}
        if len(first) != len(explicit) or len(second) != len(explicit):
            raise ValueError("Series matching must be one-to-one")
        if first - left or second - right:
            raise ValueError("Series matching refers to an unavailable localization ID")
        return explicit
    if "amodal" in truth.maps and "amodal" in prediction.maps:
        return [(i + 1, j + 1) for i, j, _ in masks]
    identifier = truth.metadata.get("sample_id")
    if truth is prediction or (
        isinstance(identifier, str)
        and identifier == prediction.metadata.get("sample_id")
    ):
        return [(identifier, identifier) for identifier in sorted(left & right)]
    return ()
