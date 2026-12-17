"""Match true and predicted chart series and pool their match statistics."""

from collections.abc import Sequence
from functools import reduce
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
