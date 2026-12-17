"""Match true and predicted chart series."""

import numpy as np

from ..sample.records import Sample
from ..sample.types import Array
from ..utils.assignment import assign_pairs
from ..utils.assignment.types import Match
from ..utils.masks import mask_iou
from .types import _SeriesPairs


def mask_matches(
    truth: Array, prediction: Array, *, minimum_iou: float = 0.5, optimal: bool = False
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
