"""Recover one curve center per occupied source column from dense fields."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
from msgspec import Struct

from ..loading.definition import MASK_INSTANCE_FIELDS, CoordinateOptions
from ..loading.frames import points_from_source
from ..sample.records import Instance, Sample
from ..utils.types import (
    Array,
    ArrayNamespace,
    aligned_arrays,
    array_of,
    floating_dtype,
)
from . import types
from .curves import as_curve, domain
from .inputs import (
    SOURCE_OPTIONS,
    CurvePrediction,
    DensePrediction,
    SourceChartPrediction,
    dense_to_source,
    same_type,
)
from .types import ReferenceReason

REFERENCE_VERSION: Final = 1


class ReferenceFailure(Struct, frozen=True):
    """Reason a series slot could not be recovered."""

    series_id: types._ReferenceSeriesId
    reason: types._ReferenceReason


class ReferenceCurves[A](Struct, frozen=True):
    """Versioned curve recovery and its per-series exclusions."""

    target: types._ReferenceTarget
    stride: types._DenseStride
    curves: types._RecoveredCurves[CurvePrediction[A]]
    failures: types._ReferenceFailures[ReferenceFailure]
    version: types._ReferenceVersion = REFERENCE_VERSION


def reference_curves[A](
    source: Sample,
    prediction: SourceChartPrediction[A],
    *,
    target: str,
    stride: int = 1,
    options: CoordinateOptions = SOURCE_OPTIONS,
    truth_ceiling: bool = False,
    series_count: int | None = None,
) -> ReferenceCurves[A]:
    """Recover curves on the source grid and express them in a record frame.

    Each occupied column must contain a single vertical run. Its midpoint is a
    point, and points in adjacent columns are linked. A contiguous run can hide
    a loop or a vertical segment, so a truth ceiling also checks the stored path.

    Args:
        source: The chart before loader placement. Its presentation sets the
            chart direction. Its paths are read only for truth ceilings.
        prediction: A chart record from `to_source`.
        target: Name of a per-series mask of shape `(S, H, W)`. A `centerline`
            of shape `(H, W)` also needs an integer `instance` map on the same
            native grid, with zero for background.
        stride: Native stride of the dense level.
        options: Frame, range, and pixel convention of the returned curves.
        truth_ceiling: Check the stored paths of true-mask inputs for geometry
            that a raster cannot show. Use false for predictions.
        series_count: Slot count of a two-dimensional centerline. None uses the
            highest instance ID on the source grid.

    Returns:
        Recovery in input slot order, on the input backend and device. Slot `s`
        is series ID `s + 1`. An excluded slot has false presence and one
        failure. Points are in increasing column order and padded on the right.

    Raises:
        ValueError: The source chart, the dense grids, the series count, or the
            output frame is invalid or missing.
    """
    if source.metadata.get("sample_id") != prediction.source.sample_id:
        raise ValueError("Prediction sample_id does not match the source chart")
    if target not in MASK_INSTANCE_FIELDS:
        raise ValueError(f"{target!r} is not a reference mask target")
    level = _level(prediction, target, stride)
    like = _hard_mask(source, prediction, level, target)
    xp, mask = array_of(like)
    _, values = array_of(level.values)
    empty = xp.zeros((0, 2), dtype=floating_dtype(xp, mask, values), device=mask.device)
    series = _series_masks(source, prediction, level, mask, series_count)
    paths, failures = _recover_slots(
        source, xp, series, empty, truth_ceiling=truth_ceiling
    )
    points, valid, links = _padded(xp, paths, empty)
    mapped = points_from_source(points, options, prediction.context, valid=valid)
    curves = CurvePrediction(
        same_type(mapped, like),
        options,
        valid=same_type(valid, like),
        links=same_type(links, like),
        present=same_type(xp.any(valid, axis=1), like),
    )
    return ReferenceCurves(target, stride, curves, failures)


def _level[A](
    prediction: SourceChartPrediction[A], name: str, stride: int
) -> DensePrediction[A]:
    """Find one native dense level.

    Returns:
        The level with its native values and canvas.

    Raises:
        ValueError: The prediction has no such level.
    """
    field = prediction.dense.get(name)
    level = field.get(stride) if isinstance(field, dict) else field
    if level is None or level.stride != stride:
        raise ValueError(f"Reference recovery needs {name!r} at stride {stride}")
    return level


def _hard_mask[A](
    source: Sample,
    prediction: SourceChartPrediction[A],
    level: DensePrediction[A],
    target: str,
) -> A:
    """Threshold the native values, then project them to the source grid.

    Returns:
        The Boolean mask of shape `(S, H, W)`, or `(H, W)` for a centerline.

    Raises:
        TypeError: The values are not an array.
        ValueError: The shape or layout does not fit the target.
    """
    values = level.values
    if not isinstance(values, Array):
        raise TypeError("Expected arrays from one Array API namespace")
    rank = len(values.shape)
    if rank != 3 and not (rank == 2 and target == "centerline"):
        raise ValueError(f"{target} needs a mask grid of shape (S, H, W)")
    if rank == 3 and level.layout == "spatial_first":
        raise ValueError(f"{target} needs spatial_last grid axes")
    hard = DensePrediction(
        values >= level.threshold,
        level.canvas,
        stride=level.stride,
        layout="spatial_last" if rank == 3 else level.layout,
    )
    return dense_to_source(hard, prediction.context, source.image.shape[:2])


def _series_masks[A](
    source: Sample,
    prediction: SourceChartPrediction[A],
    level: DensePrediction[A],
    mask: Array,
    series_count: int | None,
) -> list[tuple[Array, bool]]:
    """Split a hard mask into series slots, by instance ID for a centerline.

    Returns:
        The `(H, W)` mask and the presence flag of each slot.

    Raises:
        ValueError: The instance map or the series count is invalid.
    """
    if len(mask.shape) == 3:
        if series_count is not None:
            raise ValueError("Only a two-dimensional centerline takes series_count")
        return [
            (mask[slot], _present(level.present, slot)) for slot in range(mask.shape[0])
        ]
    instance = _level(prediction, "instance", level.stride)
    xp, _, ids = aligned_arrays(level.values, instance.values)
    if instance.canvas != level.canvas or not xp.isdtype(ids.dtype, "integral"):
        raise ValueError("Instance labels must be integers on the centerline grid")
    native = xp.astype(ids, xp.int64)
    if bool(xp.any(native < 0)):
        raise ValueError("Instance IDs must be nonnegative")
    labels = dense_to_source(
        DensePrediction(
            native, instance.canvas, stride=instance.stride, layout=instance.layout
        ),
        prediction.context,
        source.image.shape[:2],
    )
    known = _present(instance.present, 0)
    largest = int(xp.max(xp.reshape(labels, (-1,)), axis=0)) if known else 0
    count = largest if series_count is None else series_count
    if count < largest:
        raise ValueError("series_count must cover the instance IDs")
    present = known and _present(level.present, 0)
    return [(mask & xp.equal(labels, slot + 1), present) for slot in range(count)]


def _present(flags: object, slot: int) -> bool:
    """Read the presence of a field or of one of its series slots.

    Returns:
        The flag of the slot.
    """
    if isinstance(flags, bool):
        return flags
    _, array = array_of(flags)
    return bool(array[slot] if array.shape else array)


def _recover_slots(
    source: Sample,
    xp: ArrayNamespace,
    series: Sequence[tuple[Array, bool]],
    empty: Array,
    *,
    truth_ceiling: bool,
) -> tuple[list[Array], tuple[ReferenceFailure, ...]]:
    """Recover the path of each series slot, or the reason that excludes it.

    Returns:
        One `(N, 2)` path per slot, which is `empty` for an excluded slot, and
        the failures in series ID order.
    """
    truth = (
        {path.id: path for path in source.paths_for_targets} if truth_ceiling else None
    )
    vertical = source.metadata.get("presentation") == "vertical_time"
    paths: list[Array] = []
    failures: list[ReferenceFailure] = []
    for series_id, (mask, present) in enumerate(series, 1):
        if not present:
            result: Array | ReferenceReason = "absent"
        elif vertical:
            result = "vertical_time"
        else:
            result = _recover_slot(xp, mask, empty.dtype, truth, series_id)
        if isinstance(result, str):
            failures.append(ReferenceFailure(series_id, result))
            result = empty
        paths.append(result)
    return paths, tuple(failures)


def _recover_slot(
    xp: ArrayNamespace,
    mask: Array,
    dtype: object,
    truth: dict[int, Instance] | None,
    series_id: int,
) -> Array | ReferenceReason:
    """Take the center of the one run in each occupied column of a series.

    Returns:
        `(N, 2)` source pixel centers, or the reason that excludes the series.
    """
    counts = xp.sum(mask, axis=0)
    (columns,) = xp.nonzero(counts)
    if not columns.shape[0]:
        return "empty"
    if truth is not None:
        reason = _truth_failure(truth.get(series_id))
        if reason is not None:
            return reason
    run_starts = xp.concat((mask[:1], mask[1:] & ~mask[:-1]), axis=0)
    if bool(xp.any(xp.sum(run_starts, axis=0) > 1)):
        return "multiple_runs"
    rows = xp.arange(mask.shape[0], dtype=xp.int64, device=mask.device)[:, None]
    totals = xp.sum(xp.where(mask, rows, 0), axis=0)[columns]
    y = 0.5 + xp.astype(totals, dtype) / xp.astype(counts[columns], dtype)
    return xp.stack((0.5 + xp.astype(columns, dtype), y), axis=-1)


def _truth_failure(path: Instance | None) -> ReferenceReason | None:
    """Check whether a stored piecewise linear path is a function of x.

    Returns:
        The reason that the path cannot be recovered, or None.
    """
    if path is None:
        return "missing_truth_path"
    points = path.path_image
    if not len(points):
        return "empty"
    ends = points[path.edges]
    step = ends[:, 1] - ends[:, 0]
    if np.any((step[:, 0] == 0) & (step[:, 1] != 0)):
        return "vertical_segment"
    # Link the two ends of each edge. The vertices without an edge stay alone.
    vertices = np.concatenate(
        (ends.reshape(-1, 2), np.delete(points, path.edges.ravel(), axis=0))
    )
    pair = np.arange(len(vertices) - 1)
    curve = as_curve(vertices, (pair % 2 == 0) & (pair < 2 * len(path.edges)))
    try:
        # The domain integral rejects a path with two y values at one x.
        domain(curve, curve)
    except ValueError:
        return "not_a_function"
    return None


def _padded(
    xp: ArrayNamespace, paths: Sequence[Array], empty: Array
) -> tuple[Array, Array, Array]:
    """Pad the recovered paths and link the points of adjacent columns.

    Returns:
        `(S, P, 2)` points, `(S, P)` valid flags, and `(S, P - 1)` links.
    """
    width = max((path.shape[0] for path in paths), default=0)
    points = xp.zeros((len(paths), width, 2), dtype=empty.dtype, device=empty.device)
    for slot, path in enumerate(paths):
        points[slot, : path.shape[0]] = path
    counts = xp.asarray(
        [path.shape[0] for path in paths], dtype=xp.int64, device=empty.device
    )
    valid = xp.arange(width, dtype=xp.int64, device=empty.device) < counts[:, None]
    links = valid[:, 1:] & xp.equal(points[:, 1:, 0] - points[:, :-1, 0], 1)
    return points, valid, links
