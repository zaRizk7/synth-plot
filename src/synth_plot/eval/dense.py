"""Score dense fields and aligned images."""

from collections.abc import Callable, Iterator, Sequence
from functools import partial
from math import hypot, isfinite, pi
from typing import Unpack

import numpy as np
from array_api_compat import device
from msgspec import Struct
from PIL import Image

from ..sample.types import Array as ImageArray
from ..utils import masks
from ..utils.assignment import assign_greedy
from ..utils.assignment.types import Match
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
from . import types
from .matching import Counts, ErrorCount, Evidence, confidence_order
from .settings import metrics_settings


class Overlap(Evidence, frozen=True):
    """Foreground areas and intersection for one supported pair."""

    truth: types._MaskArea
    prediction: types._MaskArea
    intersection: types._MaskIntersection

    def iou(self) -> float:
        """Score intersection over union.

        Returns:
            Intersection over union, or one for an empty pair.
        """
        union = self.truth + self.prediction - self.intersection
        return masks.iou_from_counts(self.intersection, union)

    def dice(self) -> float:
        """Score overlap relative to total foreground area.

        Returns:
            Twice the intersection over total area, or one for empty masks.
        """
        area = self.truth + self.prediction
        return 2 * self.intersection / area if area else 1.0


class Coverage(Evidence, frozen=True):
    """Support counts and covered pixels in the two directions."""

    truth: types._MaskArea
    prediction: types._MaskArea
    truth_covered: types._CoveredMaskArea
    prediction_covered: types._CoveredMaskArea

    def precision(self) -> float:
        """Measure how much prediction lies within range of truth.

        Returns:
            The fraction of covered prediction pixels, or one for an empty pair.
        """
        if not self.prediction:
            return float(self.truth == 0)
        return self.prediction_covered / self.prediction

    def recall(self) -> float:
        """Measure how much truth lies within range of the prediction.

        Returns:
            The fraction of covered truth pixels, or one for an empty pair.
        """
        if not self.truth:
            return float(self.prediction == 0)
        return self.truth_covered / self.truth

    def f1(self) -> float:
        """Combine precision and recall.

        Returns:
            The harmonic mean of the directed coverage fractions.
        """
        precision, recall = self.precision(), self.recall()
        total = precision + recall
        return 2 * precision * recall / total if total else 0.0


class Panoptic(Evidence, frozen=True):
    """Chart-local match count, eligible series counts, and matched IoU sum."""

    matches: types._MatchCount
    truth: types._TruthCount
    prediction: types._PredictionCount
    iou: types._MatchedMaskIoU

    def recognition(self) -> float | None:
        """Score recognition from chart-local matches.

        Returns:
            Instance F1, or None without eligible instances.
        """
        return Counts(self.truth, self.prediction, self.matches).f1()

    def segmentation(self) -> float | None:
        """Score segmentation on matched instances.

        Returns:
            Mean matched IoU, or None without matches.
        """
        return self.iou / self.matches if self.matches else None

    def quality(self) -> float | None:
        """Score segmentation with a penalty for unmatched instances.

        Returns:
            IoU sum over matches plus half the misses and extras, or None
            without eligible instances.
        """
        total = self.truth + self.prediction
        return 2 * self.iou / total if total else None


class MaskMatches(Struct, frozen=True):
    """One chart's pairs and eligible truth and prediction mask counts."""

    pairs: types._MaskPairs
    truth: types._TruthCount
    prediction: types._PredictionCount

    def contributions(self) -> dict[int, Contribution[Panoptic]]:
        """Build all three quality measures from the same matches.

        Returns:
            Counts and matched IoU sum for the panoptic reducers.
        """
        matched_iou = sum(iou for _, _, iou in self.pairs)
        stats = Panoptic(len(self.pairs), self.truth, self.prediction, matched_iou)
        return {1: Contribution(stats, self.truth)}


class _InstanceMask(Struct, frozen=True):
    """One series mask with its area and tolerance neighborhood."""

    slot: types._MaskSlot
    mask: types._MaskGrid
    area: types._MaskArea
    near: types._MaskNeighborhood


class RankedPixels(Evidence, frozen=True):
    """Binary targets and confidence scores retained by chart and device."""

    blocks: types._PixelBlocks

    def average_precision(self) -> Array | None:
        """Weight the precision at each distinct score by its recall increment.

        Returns:
            Average precision, or None without positive targets.
        """
        xp, _ = array_of(self.blocks[0][0])
        hits = xp.concat(
            [xp.astype(truth, xp.int64) for truth, _ in self.blocks], axis=0
        )
        if not bool(xp.any(xp.not_equal(hits, 0))):
            return None
        order, ranked = confidence_order([scores for _, scores in self.blocks])
        last = xp.ones_like(order[-1:], dtype=xp.bool)
        ends = xp.concat((xp.not_equal(ranked[:-1], ranked[1:]), last), axis=0)
        found = xp.cumulative_sum(hits[order], axis=0)
        ranks = 1 + xp.arange(hits.shape[0], dtype=xp.int64, device=hits.device)
        selected = found[ends]
        first = xp.zeros_like(selected[:1])
        previous = xp.concat((first, selected[:-1]), axis=0)
        precision = xp.astype(selected, ranked.dtype) / xp.astype(
            ranks[ends], ranked.dtype
        )
        increments = xp.astype(selected - previous, ranked.dtype)
        total = xp.astype(found[-1], ranked.dtype)
        return xp.sum(precision * increments) / total


def _tolerance(value: float | None, default: float) -> float:
    """Resolve and check a distance in source pixels.

    Returns:
        The given distance, or the default.

    Raises:
        ValueError: The distance is negative or not finite.
    """
    value = default if value is None else value
    if not isfinite(value) or value < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    return value


def _pad_mask(xp: ArrayNamespace, mask: Array, rows: int, cols: int) -> Array:
    """Pad the rows and columns of a Boolean mask with background.

    Returns:
        The mask with the given padding on each side.
    """
    height, width = mask.shape
    padded = xp.zeros(
        (height + 2 * rows, width + 2 * cols), dtype=xp.bool, device=device(mask)
    )
    padded[rows : rows + height, cols : cols + width] = mask
    return padded


def _near(xp: ArrayNamespace, mask: Array, tolerance: float) -> Array:
    """Find the pixels within an inclusive Euclidean distance of foreground.

    Compare one raster offset at a time to keep the working memory
    proportional to the grid size.

    Returns:
        A Boolean mask of pixels within tolerance of a foreground pixel.
    """
    if tolerance < 1 or not bool(xp.any(mask)):
        return mask
    height, width = mask.shape
    if tolerance >= hypot(height - 1, width - 1):
        return xp.ones_like(mask, dtype=xp.bool)
    row_radius = min(height - 1, int(tolerance))
    col_radius = min(width - 1, int(tolerance))
    padded = _pad_mask(xp, mask, row_radius, col_radius)
    matches = mask
    for row in range(2 * row_radius + 1):
        for col in range(2 * col_radius + 1):
            if hypot(row - row_radius, col - col_radius) <= tolerance:
                matches = matches | padded[row : row + height, col : col + width]
    return matches


def _mask_boundary(xp: ArrayNamespace, mask: Array) -> Array:
    """Find the inner four-connected boundary of a mask.

    Returns:
        The foreground pixels with at least one background neighbor, where
        pixels outside the grid are background.
    """
    padded = _pad_mask(xp, mask, 1, 1)
    interior = padded[:-2, 1:-1] & padded[2:, 1:-1]
    interior = interior & padded[1:-1, :-2] & padded[1:-1, 2:]
    return mask & ~interior


def _neighbors(xp: ArrayNamespace, mask: Array) -> tuple[Array, ...]:
    """Read the eight neighbors clockwise from the north.

    Returns:
        Boolean neighbor grids with background beyond the image.
    """
    padded = _pad_mask(xp, mask, 1, 1)
    return (
        padded[:-2, 1:-1],
        padded[:-2, 2:],
        padded[1:-1, 2:],
        padded[2:, 2:],
        padded[2:, 1:-1],
        padded[2:, :-2],
        padded[1:-1, :-2],
        padded[:-2, :-2],
    )


def _count(xp: ArrayNamespace, *grids: Array) -> Array:
    """Count Boolean neighbor conditions in each cell.

    Returns:
        One count per cell.
    """
    count = xp.astype(grids[0], xp.float32)
    for grid in grids[1:]:
        count = count + xp.astype(grid, xp.float32)
    return count


def _thinning_step(xp: ArrayNamespace, mask: Array, *, second: bool) -> Array:
    """Select deletable pixels for one Guo–Hall thinning subiteration.

    Returns:
        Foreground pixels that can be removed together.
    """
    n, ne, e, se, s, sw, w, nw = _neighbors(xp, mask)
    groups = _count(xp, ~n & (ne | e), ~e & (se | s), ~s & (sw | w), ~w & (nw | n))
    first_pairs = _count(xp, nw | n, ne | e, se | s, sw | w)
    second_pairs = _count(xp, n | ne, e | se, s | sw, w | nw)
    pairs = xp.where(first_pairs < second_pairs, first_pairs, second_pairs)
    protected = (n | ne | ~se) & e if second else (s | sw | ~nw) & w
    return mask & xp.equal(groups, 1) & (pairs >= 2) & (pairs < 4) & ~protected


def _skeleton(xp: ArrayNamespace, mask: Array) -> Array:
    """Thin a Boolean mask with two Guo–Hall subiterations per pass.

    Returns:
        The converged eight-connected skeleton on the same grid and device.
    """
    while True:
        first = _thinning_step(xp, mask, second=False)
        mask = mask & ~first
        second = _thinning_step(xp, mask, second=True)
        if not bool(xp.any(first | second)):
            return mask
        mask = mask & ~second


def _overlap(
    xp: ArrayNamespace, truth: Array, prediction: Array, areas: tuple[int, int]
) -> Overlap:
    """Count the shared foreground of two supported masks.

    Returns:
        Foreground and intersection counts.
    """
    return Overlap(*areas, int(xp.count_nonzero(truth & prediction)))


def _coverage(
    xp: ArrayNamespace,
    truth: Array,
    prediction: Array,
    ranges: tuple[Array, Array],
    areas: tuple[int, int],
) -> Coverage:
    """Count the pixels of each mask that lie in the range of the other.

    Returns:
        The given areas and both covered counts.
    """
    truth_range, prediction_range = ranges
    return Coverage(
        *areas,
        int(xp.count_nonzero(truth & prediction_range)),
        int(xp.count_nonzero(prediction & truth_range)),
    )


def _tolerance_coverage(
    xp: ArrayNamespace,
    truth: Array,
    prediction: Array,
    areas: tuple[int, int],
    *,
    tolerance: float,
) -> Coverage:
    """Compare two masks within a tolerance.

    Returns:
        Counts of foreground pixels covered within the opposite tolerance.
    """
    ranges = _near(xp, truth, tolerance), _near(xp, prediction, tolerance)
    return _coverage(xp, truth, prediction, ranges, areas)


def _boundary_coverage(
    xp: ArrayNamespace,
    truth: Array,
    prediction: Array,
    _areas: tuple[int, int],
    *,
    tolerance: float,
) -> Coverage:
    """Compare the inner boundaries of two masks within a tolerance.

    Returns:
        Tolerance counts between the boundaries.
    """
    a, b = _mask_boundary(xp, truth), _mask_boundary(xp, prediction)
    areas = masks.mask_area(a), masks.mask_area(b)
    return _tolerance_coverage(xp, a, b, areas, tolerance=tolerance)


def _skeleton_coverage(
    xp: ArrayNamespace, truth: Array, prediction: Array, _areas: tuple[int, int]
) -> Coverage:
    """Compare each mask skeleton with the opposite foreground.

    Returns:
        Counts of skeleton pixels contained in the opposite foreground.
    """
    a, b = _skeleton(xp, truth), _skeleton(xp, prediction)
    areas = masks.mask_area(a), masks.mask_area(b)
    return _coverage(xp, a, b, (truth, prediction), areas)


def _check_labels(labels: Sequence[int]) -> Sequence[int]:
    """Check for duplicate or noninteger labels.

    Returns:
        The labels in their given order.

    Raises:
        ValueError: A label repeats or is not an integer.
    """
    if any(type(label) is not int for label in labels) or len(set(labels)) != len(
        labels
    ):
        raise ValueError("Label IDs must be distinct integers")
    return labels


def _unique_ids(xp: ArrayNamespace, grid: Array) -> list[int]:
    """Read the distinct IDs of an integer array.

    Returns:
        The IDs as Python integers.
    """
    unique = xp.unique_values(grid)
    return [int(unique[index]) for index in range(unique.shape[0])]


def _foreground_labels(xp: ArrayNamespace, *grids: Array) -> list[int]:
    """Find the foreground labels across the grids.

    Returns:
        The sorted nonzero label IDs, with 1 for a Boolean grid.
    """
    found: set[int] = set()
    for grid in grids:
        boolean = xp.isdtype(grid.dtype, "bool")
        found.update((1,) if boolean else _unique_ids(xp, grid))
    return sorted(found - {0})


def _label_masks(
    xp: ArrayNamespace,
    truth: Array,
    prediction: Array,
    *,
    selected_labels: Sequence[int] | None,
    plane_labels: Sequence[int] | None,
) -> Iterator[tuple[int, Array, Array, int | None]]:
    """Select aligned Boolean pairs in label order.

    Yields:
        Label ID, truth mask, prediction mask, and plane index if applicable.

    Raises:
        TypeError: The grids or planes have an unsupported dtype.
        ValueError: The shapes or the label IDs do not fit the grids.
    """
    if len(truth.shape) == 3:
        if not all(xp.isdtype(item.dtype, "bool") for item in (truth, prediction)):
            raise TypeError("Expected Boolean label planes")
        count = truth.shape[0]
        labels = range(1, count + 1) if plane_labels is None else plane_labels
        if len(labels) != count:
            raise ValueError("Supply one plane_labels ID per plane")
        planes = dict(zip(_check_labels(labels), range(count), strict=True))
        for label in _check_labels(
            labels if selected_labels is None else selected_labels
        ):
            if label not in planes:
                raise ValueError(f"selected_labels ID {label} has no plane")
            index = planes[label]
            yield label, truth[index], prediction[index], index
        return
    if len(truth.shape) != 2 or plane_labels is not None:
        raise ValueError("Expected a label grid or Boolean planes")
    if not all(
        xp.isdtype(item.dtype, ("integral", "bool")) for item in (truth, prediction)
    ):
        raise TypeError("Expected Boolean or integer label grids")
    if selected_labels is None:
        selected_labels = _foreground_labels(xp, truth, prediction)
    for label in _check_labels(selected_labels):
        yield (
            label,
            masks.equals_label(xp, truth, label),
            masks.equals_label(xp, prediction, label),
            None,
        )


def _grid_support(grid: Array, valid: object | None) -> Array | None:
    """Check the validity of a source grid or of its label planes.

    Returns:
        Shared (H, W) support, support per plane, or None without validity.

    Raises:
        ValueError: The support does not match the grid.
    """
    if valid is None:
        return None
    support = masks.boolean_support(grid, valid)
    if support.shape == (1, *grid.shape[-2:]):
        support = support[0]
    if support.shape not in (grid.shape[-2:], grid.shape):
        raise ValueError("Validity must match the source grid or label planes")
    return support


def _mask_contributions[T](
    y_true: object,
    y_pred: object,
    *,
    valid: object | None,
    selected_labels: Sequence[int] | None,
    plane_labels: Sequence[int] | None,
    count: Callable[[ArrayNamespace, Array, Array, tuple[int, int]], T],
) -> dict[int, Contribution[T] | None]:
    """Measure each selected label on its eligible cells.

    Returns:
        Counts and truth area by label. A label without eligible cells is None,
        except that integer labels without foreground on either side are
        omitted unless selected. Supported empty binary masks and planes remain
        eligible.
    """
    xp, truth, prediction = aligned_arrays(y_true, y_pred, same_shape=True)
    support = _grid_support(truth, valid)
    binary = all(xp.isdtype(item.dtype, "bool") for item in (truth, prediction))
    shared = support is None or len(support.shape) == 2
    blank = support is not None and shared and not masks.mask_area(support)
    result: dict[int, Contribution[T] | None] = {}
    for label, a, b, index in _label_masks(
        xp,
        truth,
        prediction,
        selected_labels=selected_labels,
        plane_labels=plane_labels,
    ):
        plane = support
        if support is not None and not shared:
            plane = support[index]
            blank = not masks.mask_area(plane)
        if plane is not None:
            a, b = a & plane, b & plane
        areas = masks.mask_area(a), masks.mask_area(b)
        empty_pair = binary and (index is not None or label in (0, 1))
        if not blank and (any(areas) or empty_pair):
            result[label] = Contribution(count(xp, a, b, areas), areas[0])
        elif selected_labels is not None or binary:
            result[label] = None
    return result


def _instance_masks(
    xp: ArrayNamespace,
    grid: Array,
    support: Array | None,
    eligible: object | None,
    tolerance: float,
) -> list[_InstanceMask]:
    """Prepare the eligible slots for pairwise matching.

    Returns:
        The eligible slots with their mask statistics.

    Raises:
        ValueError: The flags do not have one entry per series.
    """
    flags = None if eligible is None else masks.boolean_support(grid, eligible)
    if flags is not None and flags.shape != grid.shape[:1]:
        raise ValueError("Instance validity must have one flag per series mask")
    result = []
    for slot in range(grid.shape[0]):
        if flags is not None and not bool(flags[slot]):
            continue
        mask = grid[slot] if support is None else grid[slot] & support
        near = _near(xp, mask, tolerance)
        result.append(_InstanceMask(slot, mask, masks.mask_area(mask), near))
    return result


def _assign_instances(
    xp: ArrayNamespace,
    truth: Sequence[_InstanceMask],
    prediction: Sequence[_InstanceMask],
    min_f: float,
) -> list[Match]:
    """Assign the pairs that meet the tolerance F1 threshold.

    Returns:
        Matched truth and prediction slots with their mask IoU.
    """
    scores = np.zeros((len(truth), len(prediction)))
    for row, a in enumerate(truth):
        for col, b in enumerate(prediction):
            ranges, areas = (a.near, b.near), (a.area, b.area)
            scores[row, col] = _coverage(xp, a.mask, b.mask, ranges, areas).f1()
    matches = []
    for row, col, _ in assign_greedy(scores, scores >= min_f):
        a, b = truth[row], prediction[col]
        overlap = _overlap(xp, a.mask, b.mask, (a.area, b.area))
        matches.append((a.slot, b.slot, overlap.iou()))
    return matches


def _match_instances(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None,
    instance_valid: object | None,
    prediction_valid: object | None,
    tolerance: float | None,
    min_f: float | None,
) -> MaskMatches:
    """Pair eligible series by descending tolerance F1 and compute matched IoU.

    Returns:
        Matches with source slot indices and IoU, and the eligible mask counts.

    Raises:
        TypeError: The masks are not Boolean.
        ValueError: The masks, validity, or thresholds are invalid.
    """
    settings = metrics_settings()
    tolerance = _tolerance(tolerance, settings.panoptic_tolerance)
    min_f = settings.panoptic_min_f if min_f is None else min_f
    if not 0 < min_f <= 1:
        raise ValueError("min_f must be greater than zero and at most one")
    xp, truth, prediction = aligned_arrays(y_true, y_pred)
    ranks = len(truth.shape), len(prediction.shape)
    if ranks != (3, 3) or truth.shape[1:] != prediction.shape[1:]:
        raise ValueError("Instance masks must have matching height and width")
    if not all(xp.isdtype(item.dtype, "bool") for item in (truth, prediction)):
        raise TypeError("Expected Boolean instance masks")
    support = None if valid is None else masks.boolean_support(truth, valid)
    if support is not None:
        if support.shape != truth.shape[1:]:
            raise ValueError("Instance masks require shared grid validity")
        if not masks.mask_area(support):
            return MaskMatches([], 0, 0)
    left = _instance_masks(xp, truth, support, instance_valid, tolerance)
    right = _instance_masks(xp, prediction, support, prediction_valid, tolerance)
    pairs = _assign_instances(xp, left, right, min_f)
    return MaskMatches(pairs, len(left), len(right))


def _aligned_entries(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None,
    truth_labels: object | None = None,
    vector: bool = False,
    cast_floating: bool = True,
) -> tuple[ArrayNamespace, Array, Array, Array | None]:
    """Select the eligible scalars or vectors and their truth categories.

    Vector validity can flag entries or their components.

    Returns:
        The namespace, finite eligible truth and predictions, and labels or None.

    Raises:
        TypeError: The fields or labels have an unsupported dtype.
        ValueError: The vectors lack two components or an entry is not finite.
    """
    xp, truth, prediction = aligned_arrays(y_true, y_pred, same_shape=True)
    if not all(
        xp.isdtype(item.dtype, ("bool", "integral", "real floating"))
        for item in (truth, prediction)
    ):
        raise TypeError("Expected real numeric fields")
    if vector and (not truth.shape or truth.shape[-1] != 2):
        raise ValueError("Vector fields must have two components in the last axis")
    terms = truth.shape[:-1] if vector else truth.shape
    if valid is None:
        support = xp.full(terms, True, dtype=xp.bool, device=truth.device)
    else:
        support = masks.boolean_support(truth, valid)
        if vector and support.shape == truth.shape:
            support = xp.all(support, axis=-1)
        support = xp.broadcast_to(support, terms)
    labels = None
    if truth_labels is not None:
        _, _, labels = aligned_arrays(truth, truth_labels)
        if not xp.isdtype(labels.dtype, "integral"):
            raise TypeError("truth_labels must contain integer IDs")
        labels = xp.broadcast_to(labels, terms)[support]
    truth, prediction = truth[support], prediction[support]
    if not bool(xp.all(xp.isfinite(truth) & xp.isfinite(prediction))):
        raise ValueError("Eligible field entries must be finite")
    if cast_floating:
        dtype = floating_dtype(xp, truth, prediction)
        truth, prediction = xp.astype(truth, dtype), xp.astype(prediction, dtype)
    return xp, truth, prediction, labels


def _error(xp: ArrayNamespace, errors: Array) -> Contribution[ErrorCount]:
    """Sum the errors of one label.

    Returns:
        The error sum and count, weighted by the count.
    """
    size = errors.shape[0]
    return Contribution(ErrorCount(xp.sum(errors), size), size)


def _error_contributions(
    xp: ArrayNamespace,
    errors: Array,
    labels: Array | None,
    selected_labels: Sequence[int] | None,
) -> dict[int, Contribution[ErrorCount]]:
    """Group the errors by truth category.

    Returns:
        Each selected label's error sum and eligible count, in order.

    Raises:
        ValueError: Labels were selected without truth categories.
    """
    if labels is None:
        if selected_labels is not None:
            raise ValueError("selected_labels requires truth_labels")
        return {1: _error(xp, errors)}
    if selected_labels is None:
        selected_labels = sorted(_unique_ids(xp, labels))
    return {
        label: _error(xp, errors[masks.equals_label(xp, labels, label)])
        for label in _check_labels(selected_labels)
    }


def _tangent_angles(
    xp: ArrayNamespace, truth: Array, prediction: Array
) -> tuple[Array, Array]:
    """Measure the directed angles between pairs of nonzero tangents.

    Returns:
        One angle in radians per nonzero pair, and the flags of those pairs.
    """
    truth_scale = xp.max(xp.abs(truth), axis=-1)
    prediction_scale = xp.max(xp.abs(prediction), axis=-1)
    eligible = (truth_scale > 0) & (prediction_scale > 0)
    # Unit-scale components keep the products of tiny tangents above zero.
    a = truth[eligible] / truth_scale[eligible][:, None]
    b = prediction[eligible] / prediction_scale[eligible][:, None]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return xp.atan2(xp.abs(cross), xp.sum(a * b, axis=-1)), eligible


def _binary_entries(
    y_true: object, y_pred: object, *, valid: object | None, probabilities: bool
) -> tuple[ArrayNamespace, Array, Array]:
    """Select binary targets and their eligible scores.

    Confidence scores keep their dtype for ranking.

    Returns:
        The namespace, targets, and scores.

    Raises:
        ValueError: A target is not binary or a probability is out of range.
    """
    xp, truth, scores, _ = _aligned_entries(
        y_true, y_pred, valid=valid, cast_floating=probabilities
    )
    if not bool(xp.all(xp.equal(truth, 0) | xp.equal(truth, 1))):
        raise ValueError("Binary targets must be zero or one")
    if probabilities and bool(xp.any((scores < 0) | (scores > 1))):
        raise ValueError("Probabilities must be in [0, 1]")
    return xp, truth, scores


_IOU = MetricReducer(Overlap.iou, Overlap.merge)
_DICE = MetricReducer(Overlap.dice, Overlap.merge)
_PRECISION = MetricReducer(Coverage.precision, Coverage.merge)
_RECALL = MetricReducer(Coverage.recall, Coverage.merge)
_F1 = MetricReducer(Coverage.f1, Coverage.merge)
_PANOPTIC = MetricReducer(Panoptic.quality, Panoptic.merge)
_RECOGNITION = MetricReducer(Panoptic.recognition, Panoptic.merge)
_SEGMENTATION = MetricReducer(Panoptic.segmentation, Panoptic.merge)
_MEAN_ERROR = MetricReducer(ErrorCount.mean, ErrorCount.merge)
_PIXEL_AP = MetricReducer(RankedPixels.average_precision, RankedPixels.merge)


@with_metric_reductions(_IOU, batch_arguments=("valid",))
def mask_iou_score(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    selected_labels: Sequence[int] | None = None,
    plane_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Overlap] | None]:
    """Score intersection over union on a Boolean or labeled source grid.

    Use integer grids (H, W) or Boolean masks (H, W) or (L, H, W).
    Select foreground by default. Use plane_labels to name aligned planes
    and selected_labels to select IDs and their order.

    Returns:
        The reduced score or the requested label or chart scores.
    """
    return _mask_contributions(
        y_true,
        y_pred,
        valid=valid,
        selected_labels=selected_labels,
        plane_labels=plane_labels,
        count=_overlap,
    )


def foreground_iou(truth: ImageArray, prediction: ImageArray) -> float:
    """Score two Boolean foreground masks with `mask_iou_score`.

    Returns:
        Intersection over union, or one for two empty masks.

    Raises:
        TypeError: The masks do not give a single score.
    """
    score = mask_iou_score(truth, prediction)
    if not isinstance(score, float):
        raise TypeError("Expected Boolean foreground masks")
    return score


def centerline_iou(truth: ImageArray, prediction: ImageArray) -> float:
    """Compare the union of the centerlines on each chart.

    Args:
        truth: Ground-truth centerline masks with one plane per series.
        prediction: Predicted centerline masks with one plane per series.

    Returns:
        Intersection over union on the shared pixel grid.

    Raises:
        ValueError: The centerlines use different pixel grids.
    """
    return foreground_iou(truth.any(axis=0), prediction.any(axis=0))


def structural_similarity_score(y_true: ImageArray, y_pred: ImageArray) -> float:
    """Measure structural similarity using the metrics extra.

    Args:
        y_true: Ground-truth RGB image of shape (H, W, 3) with values 0 to 255.
        y_pred: Predicted RGB image. It is resized to the ground-truth grid.

    Returns:
        The structural similarity score. A score of one means identical images.

    Raises:
        ImportError: The optional scikit-image package is unavailable.
        ValueError: The ground-truth image is less than three pixels wide or high.
    """
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:
        raise ImportError(
            "Install synth-plot[metrics] to measure corruption similarity"
        ) from exc
    image = Image.fromarray(y_pred)
    if y_true.shape != y_pred.shape:
        image = image.resize(
            (y_true.shape[1], y_true.shape[0]), Image.Resampling.BILINEAR
        )
    window = min(7, *y_true.shape[:2])
    if window % 2 == 0:
        window -= 1
    if window < 3:
        raise ValueError("SSIM needs an image at least three pixels wide and high")
    result = structural_similarity(
        y_true,
        np.asarray(image),
        channel_axis=2,
        data_range=255,
        win_size=window,
    )
    return float(result[0] if isinstance(result, tuple) else result)


@with_metric_reductions(_DICE, batch_arguments=("valid",))
def mask_dice_score(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    selected_labels: Sequence[int] | None = None,
    plane_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Overlap] | None]:
    """Score twice the intersection over the sum of foreground areas.

    Use integer grids (H, W) or Boolean masks (H, W) or (L, H, W).
    Select foreground by default. Use plane_labels to name aligned planes
    and selected_labels to select IDs and their order.

    Returns:
        The reduced score or the requested label or chart scores.
    """
    return _mask_contributions(
        y_true,
        y_pred,
        valid=valid,
        selected_labels=selected_labels,
        plane_labels=plane_labels,
        count=_overlap,
    )


@with_metric_reductions(_F1, batch_arguments=("valid",))
def boundary_f1_score(
    y_true: object,
    y_pred: object,
    *,
    tolerance: float | None = None,
    valid: object | None = None,
    selected_labels: Sequence[int] | None = None,
    plane_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Coverage] | None]:
    """Score the inner boundaries at an inclusive source-pixel tolerance.

    Use integer grids (H, W) or Boolean masks (H, W) or (L, H, W).
    Select foreground by default. Use plane_labels to name aligned planes
    and selected_labels to select IDs and their order.

    Returns:
        The reduced score or the requested label or chart scores.
    """
    tolerance = _tolerance(tolerance, metrics_settings().thin_tolerance)
    return _mask_contributions(
        y_true,
        y_pred,
        valid=valid,
        selected_labels=selected_labels,
        plane_labels=plane_labels,
        count=partial(_boundary_coverage, tolerance=tolerance),
    )


@with_metric_reductions(_PRECISION, batch_arguments=("valid",))
def tolerance_precision_score(
    y_true: object,
    y_pred: object,
    *,
    tolerance: float | None = None,
    valid: object | None = None,
    selected_labels: Sequence[int] | None = None,
    plane_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Coverage] | None]:
    """Score the share of prediction pixels within tolerance of truth.

    Use integer grids (H, W) or Boolean masks (H, W) or (L, H, W).
    Select foreground by default. Use plane_labels to name aligned planes
    and selected_labels to select IDs and their order.

    Returns:
        The reduced score or the requested label or chart scores.
    """
    tolerance = _tolerance(tolerance, metrics_settings().thin_tolerance)
    return _mask_contributions(
        y_true,
        y_pred,
        valid=valid,
        selected_labels=selected_labels,
        plane_labels=plane_labels,
        count=partial(_tolerance_coverage, tolerance=tolerance),
    )


@with_metric_reductions(_RECALL, batch_arguments=("valid",))
def tolerance_recall_score(
    y_true: object,
    y_pred: object,
    *,
    tolerance: float | None = None,
    valid: object | None = None,
    selected_labels: Sequence[int] | None = None,
    plane_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Coverage] | None]:
    """Score the share of truth pixels within tolerance of prediction.

    Use integer grids (H, W) or Boolean masks (H, W) or (L, H, W).
    Select foreground by default. Use plane_labels to name aligned planes
    and selected_labels to select IDs and their order.

    Returns:
        The reduced score or the requested label or chart scores.
    """
    tolerance = _tolerance(tolerance, metrics_settings().thin_tolerance)
    return _mask_contributions(
        y_true,
        y_pred,
        valid=valid,
        selected_labels=selected_labels,
        plane_labels=plane_labels,
        count=partial(_tolerance_coverage, tolerance=tolerance),
    )


@with_metric_reductions(_F1, batch_arguments=("valid",))
def tolerance_f1_score(
    y_true: object,
    y_pred: object,
    *,
    tolerance: float | None = None,
    valid: object | None = None,
    selected_labels: Sequence[int] | None = None,
    plane_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Coverage] | None]:
    """Score the harmonic mean of the two directed tolerance scores.

    Use integer grids (H, W) or Boolean masks (H, W) or (L, H, W).
    Select foreground by default. Use plane_labels to name aligned planes
    and selected_labels to select IDs and their order.

    Returns:
        The reduced score or the requested label or chart scores.
    """
    tolerance = _tolerance(tolerance, metrics_settings().thin_tolerance)
    return _mask_contributions(
        y_true,
        y_pred,
        valid=valid,
        selected_labels=selected_labels,
        plane_labels=plane_labels,
        count=partial(_tolerance_coverage, tolerance=tolerance),
    )


@with_metric_reductions(_F1, batch_arguments=("valid",))
def cldice_score(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    selected_labels: Sequence[int] | None = None,
    plane_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[Coverage] | None]:
    """Score the overlap of each skeleton with the opposite foreground.

    Use integer grids (H, W) or Boolean masks (H, W) or (L, H, W).
    Select foreground by default. Use plane_labels to name aligned planes
    and selected_labels to select IDs and their order.

    Returns:
        The reduced score or the requested label or chart scores.
    """
    return _mask_contributions(
        y_true,
        y_pred,
        valid=valid,
        selected_labels=selected_labels,
        plane_labels=plane_labels,
        count=_skeleton_coverage,
    )


def match_mask_instances(
    y_true: object,
    y_pred: object,
    *,
    tolerance: float | None = None,
    min_f: float | None = None,
    valid: object | None = None,
    instance_valid: object | None = None,
    prediction_valid: object | None = None,
) -> list[Match]:
    """Match eligible Boolean series at an inclusive tolerance F1 threshold.

    Args:
        y_true: True series masks of shape (S, H, W).
        y_pred: Predicted masks on the same grid and device.
        tolerance: Inclusive distance in source pixels.
        min_f: Minimum tolerance F1 for a match, greater than zero.
        valid: Shared Boolean support on the source grid.
        instance_valid: Boolean truth flags, one per slot. None includes all.
        prediction_valid: Boolean prediction flags. None includes all.

    Returns:
        Matched truth and prediction slots with their mask IoU.
    """
    return _match_instances(
        y_true,
        y_pred,
        valid=valid,
        instance_valid=instance_valid,
        prediction_valid=prediction_valid,
        tolerance=tolerance,
        min_f=min_f,
    ).pairs


@with_metric_reductions(
    _PANOPTIC,
    batch_arguments=("valid", "instance_valid", "prediction_valid"),
)
def panoptic_quality_score(
    y_true: object,
    y_pred: object,
    *,
    tolerance: float | None = None,
    min_f: float | None = None,
    valid: object | None = None,
    instance_valid: object | None = None,
    prediction_valid: object | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Panoptic]]:
    """Score matched mask IoU with a penalty for misses and extras.

    See match_mask_instances for mask eligibility and matching options.

    Returns:
        One score or the requested chart scores. None marks unavailable evidence.
    """
    return _match_instances(
        y_true,
        y_pred,
        valid=valid,
        instance_valid=instance_valid,
        prediction_valid=prediction_valid,
        tolerance=tolerance,
        min_f=min_f,
    ).contributions()


@with_metric_reductions(
    _RECOGNITION,
    batch_arguments=("valid", "instance_valid", "prediction_valid"),
)
def recognition_quality_score(
    y_true: object,
    y_pred: object,
    *,
    tolerance: float | None = None,
    min_f: float | None = None,
    valid: object | None = None,
    instance_valid: object | None = None,
    prediction_valid: object | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Panoptic]]:
    """Score F1 over eligible series and chart-local matches.

    See match_mask_instances for mask eligibility and matching options.

    Returns:
        One score or the requested chart scores. None marks unavailable evidence.
    """
    return _match_instances(
        y_true,
        y_pred,
        valid=valid,
        instance_valid=instance_valid,
        prediction_valid=prediction_valid,
        tolerance=tolerance,
        min_f=min_f,
    ).contributions()


@with_metric_reductions(
    _SEGMENTATION,
    batch_arguments=("valid", "instance_valid", "prediction_valid"),
)
def segmentation_quality_score(
    y_true: object,
    y_pred: object,
    *,
    tolerance: float | None = None,
    min_f: float | None = None,
    valid: object | None = None,
    instance_valid: object | None = None,
    prediction_valid: object | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[Panoptic]]:
    """Score mean IoU of chart-local mask matches.

    See match_mask_instances for mask eligibility and matching options.

    Returns:
        One score or the requested chart scores. None marks unavailable evidence.
    """
    return _match_instances(
        y_true,
        y_pred,
        valid=valid,
        instance_valid=instance_valid,
        prediction_valid=prediction_valid,
        tolerance=tolerance,
        min_f=min_f,
    ).contributions()


@with_metric_reductions(_MEAN_ERROR, batch_arguments=("valid", "truth_labels"))
def mean_absolute_error(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    truth_labels: object | None = None,
    selected_labels: Sequence[int] | None = None,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[ErrorCount]]:
    """Score the mean absolute difference on eligible aligned entries.

    Use truth_labels for integer categories and selected_labels for their order.

    Returns:
        The reduced error or the requested chart or label scores.
    """
    xp, truth, prediction, labels = _aligned_entries(
        y_true, y_pred, valid=valid, truth_labels=truth_labels
    )
    errors = xp.abs(prediction - truth)
    return _error_contributions(xp, errors, labels, selected_labels)


@with_metric_reductions(_MEAN_ERROR, batch_arguments=("valid", "truth_labels"))
def vector_endpoint_error(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    truth_labels: object | None = None,
    selected_labels: Sequence[int] | None = None,
    p: float = 2,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[ErrorCount]]:
    """Score the mean Lp error of eligible (x, y) vectors in a common frame.

    The component axis is last. Use p >= 1 or positive infinity.

    Returns:
        The reduced vector error or the requested chart or label errors.

    Raises:
        ValueError: The order p is less than one.
    """
    if not p >= 1:
        raise ValueError("p must be at least one, or positive infinity")
    xp, truth, prediction, labels = _aligned_entries(
        y_true, y_pred, valid=valid, truth_labels=truth_labels, vector=True
    )
    errors = xp.linalg.vector_norm(prediction - truth, axis=-1, ord=p)
    return _error_contributions(xp, errors, labels, selected_labels)


@with_metric_reductions(_MEAN_ERROR, batch_arguments=("valid", "truth_labels"))
def tangent_angle_error(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    truth_labels: object | None = None,
    selected_labels: Sequence[int] | None = None,
    degrees: bool = False,
    **reductions: Unpack[ReductionOptions],
) -> dict[int, Contribution[ErrorCount]]:
    """Score mean directed angle between eligible nonzero (x, y) tangents.

    Returns:
        The mean angle in radians, or degrees when degrees is true.
    """
    xp, truth, prediction, labels = _aligned_entries(
        y_true, y_pred, valid=valid, truth_labels=truth_labels, vector=True
    )
    angles, eligible = _tangent_angles(xp, truth, prediction)
    if degrees:
        angles = angles * 180 / pi
    labels = None if labels is None else labels[eligible]
    return _error_contributions(xp, angles, labels, selected_labels)


@with_metric_reductions(_PIXEL_AP, batch_arguments=("valid",))
def binary_average_precision_score(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[RankedPixels]]:
    """Score precision at each distinct confidence by its recall increment.

    Returns:
        Average precision, or None when there are no eligible positives.
    """
    xp, truth, scores = _binary_entries(
        y_true, y_pred, valid=valid, probabilities=False
    )
    positives = int(xp.sum(truth))
    return {1: Contribution(RankedPixels(((truth, scores),)), positives)}


@with_metric_reductions(_MEAN_ERROR, batch_arguments=("valid",))
def brier_score_loss(
    y_true: object,
    y_pred: object,
    *,
    valid: object | None = None,
    **reductions: Unpack[BatchReductionOptions],
) -> dict[int, Contribution[ErrorCount]]:
    """Score mean squared error between binary truth and predicted probabilities.

    Returns:
        Brier loss, or None without eligible entries.
    """
    xp, truth, prediction = _binary_entries(
        y_true, y_pred, valid=valid, probabilities=True
    )
    return {1: _error(xp, (prediction - truth) ** 2)}
