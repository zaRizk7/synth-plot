"""Derive dense ink and path fields at an output stride.

Use `ink_maps` to turn per-series coverage into the requested ink fields on a
`ceil(H / stride) × ceil(W / stride)` grid, and `ink_supervision` to mark the
cells those fields may be trained on. Use `scale_instances` and `path_maps` for
the path fields, and `path_supervision` for their masks.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Iterator, Mapping
from typing import Literal

import numpy as np
from msgspec.structs import replace

from ..fields.landmarks import landmark_fields, landmark_heatmaps
from ..fields.masks import paint_order, segmentation
from ..fields.paths import DENSE_FIELDS, nearest_segments, step_slices
from ..render.layers import stroke_segments
from ..sample.records import Instance, Sample
from ..sample.types import Array, Box
from .definition import (
    FLOAT_INK_FIELDS,
    SERIES_MAPS,
    MapOptions,
    option_of,
    required_option,
)
from .types import EmptyPolicy, Options

# Dense fields whose supervision reads the distance at their own radius.
_NEEDS_DISTANCE = frozenset(("offset", "tangent"))


def downsample(values: Array, stride: int, *, reduce: Literal["mean", "any"]) -> Array:
    """Reduce the last two axes in blocks of `stride × stride` pixels.

    The axes are zero-padded to a multiple of `stride`. `mean` divides each block
    sum by the number of pixels that lie inside the image, so edge blocks are not
    darkened by the padding. `any` is a logical OR over the block.

    Args:
        values: Array with the image rows and columns on its last two axes.
        stride: Block side in pixels.
        reduce: Block reduction, `mean` or `any`.

    Returns:
        Array with the last two axes of size `ceil(H / stride)` and
        `ceil(W / stride)`.
    """
    if stride == 1:
        return values.astype(bool) if reduce == "any" else values
    height, width = values.shape[-2:]
    rows, cols = math.ceil(height / stride), math.ceil(width / stride)
    pad = [(0, 0)] * (values.ndim - 2) + [
        (0, rows * stride - height),
        (0, cols * stride - width),
    ]
    blocks = np.pad(values, pad).reshape(*values.shape[:-2], rows, stride, cols, stride)
    if reduce == "any":
        return blocks.astype(bool).any(axis=(-3, -1))
    dtype = values.dtype if values.dtype.kind == "f" else np.float32
    present = np.outer(_extent(height, stride), _extent(width, stride)).astype(dtype)
    mean: Array = blocks.sum(axis=(-3, -1), dtype=dtype) / present
    return mean


def _extent(size: int, stride: int) -> Array:
    """Return the in-image pixels along one axis for each block.

    Args:
        size: Axis length in pixels.
        stride: Block side in pixels.

    Returns:
        `ceil(size / stride)` counts. Every block holds `stride` pixels except
        the last, which holds `size - stride * (count - 1)`. A full last block
        holds a stride's worth, so `_extent(16, 8)` is `[8, 8]`.
    """
    count = math.ceil(size / stride)
    extent = np.full(count, stride, dtype=np.int64)
    extent[-1] = size - stride * (count - 1)
    return extent


def draw_order(sample: Sample, count: int) -> tuple[int, ...]:
    """Return the zero-based series paint order of a chart.

    Args:
        sample: Chart whose metadata may carry a one-based `draw_order`.
        count: Number of series, used when the chart stores no order.

    Returns:
        Series indices from the first painted to the last.
    """
    stored = paint_order(sample.metadata)
    return tuple(range(count)) if stored is None else stored


def ink_maps(
    coverage: Array,
    visible: Array,
    names: Collection[str],
    *,
    stride: int,
    threshold: float,
    order: tuple[int, ...],
) -> dict[str, Array]:
    """Build the requested ink fields at an output stride.

    Float fields come from the block-averaged coverage. Bool and label fields use
    coverage with values at or below `threshold` zeroed first, so a block holds
    ink when any of its pixels exceeds the threshold.

    Args:
        coverage: Per-series coverage of shape `(S, H, W)`.
        visible: Per-series visible coverage of shape `(S, H, W)`.
        names: Ink field names to build.
        stride: Output stride in pixels.
        threshold: Coverage at or below this value is not ink.
        order: Zero-based series paint order.

    Returns:
        The requested fields keyed by name, each of grid size
        `ceil(H / stride) × ceil(W / stride)`.
    """
    requested = set(names)
    maps: dict[str, Array] = {}
    soft = requested & FLOAT_INK_FIELDS
    if soft:
        maps.update(
            segmentation(
                downsample(coverage, stride, reduce="mean"),
                downsample(visible, stride, reduce="mean"),
                soft,
                order,
            )
        )
    hard = requested - FLOAT_INK_FIELDS
    if hard:
        inked = [
            np.where(array > threshold, array, 0).astype(array.dtype)
            for array in (coverage, visible)
        ]
        maps.update(
            segmentation(
                downsample(inked[0], stride, reduce="mean"),
                downsample(inked[1], stride, reduce="mean"),
                hard,
                order,
            )
        )
    return maps


def ink_supervision(
    name: str, array: Array, valid: Array, present: Array, *, stride: int
) -> Array:
    """Mark where an ink field is supervised.

    A grid cell is supervised when any pixel of its block is valid. Per-series
    fields are further limited to the slots that hold a series.

    Args:
        name: Ink field name.
        array: The field at its output stride.
        valid: Valid pixels of the output image, shape `(H, W)`.
        present: Slots that hold a series, one flag for each slot of `array`.
        stride: Output stride of `array` in pixels.

    Returns:
        Boolean mask with the shape of `array`.

    Raises:
        ValueError: `array` is not the stride grid of `valid`, or `present`
            does not have one flag for each series slot.
    """
    grid = downsample(valid, stride, reduce="any")
    if grid.shape != array.shape[-2:]:
        rows, cols = array.shape[-2:]
        raise ValueError(
            f"{name} at stride {stride} needs a {grid.shape[0]} x {grid.shape[1]} "
            f"grid, not {rows} x {cols}"
        )
    if name not in SERIES_MAPS:
        return grid
    if present.shape != array.shape[:1]:
        raise ValueError(
            f"{name} has {array.shape[0]} series slots, "
            f"but present has {present.shape[0]} flags"
        )
    return present[:, None, None] & grid


def scale_instances(instances: list[Instance], stride: int) -> list[Instance]:
    """Express instance paths in the coordinates of a stride grid.

    Args:
        instances: Series with paths in output pixels.
        stride: Output stride in pixels.

    Returns:
        New instances whose `path_image` and `observations_image` are divided by
        `stride`. Other fields are shared with the inputs.
    """
    return [
        replace(
            item,
            path_image=item.path_image / stride,
            observations_image=item.observations_image / stride,
        )
        for item in instances
    ]


def centerline_raster(
    instances: list[Instance], shape: tuple[int, int], clip: Box, *, slots: int
) -> Array:
    """Draw each series' path as a one pixel Agg line.

    Args:
        instances: Series whose `edges` select the drawn segments of `path_image`.
        shape: Raster height and width.
        clip: Clip box `(left, top, right, bottom)` in the raster's pixels.
        slots: Number of series layers, at least the largest series id.

    Returns:
        Boolean array of shape `(slots, h, w)`, true where the line has
        coverage. Layer `s` holds series id `s + 1`.
    """
    nothing = (np.zeros((0, 2)), np.zeros((0, 2), dtype=np.int64))
    paths = [nothing] * slots
    for item in instances:
        paths[item.id - 1] = (item.path_image, item.edges)
    return stroke_segments(paths, shape, clip)


def path_maps(
    instances: list[Instance],
    shape: tuple[int, int],
    names: Collection[str],
    options: Mapping[str, Options],
    *,
    plot_box: Box,
    slots: int | None = None,
) -> dict[str, Array]:
    """Build the requested path fields on a grid.

    Instances and `plot_box` are in the grid's own pixels, so use
    `scale_instances` first for a stride above 1. Each field takes its radius,
    steps, and sigma from its entry in `options`, in grid pixels. Per-series
    fields give slot `s` to series id `s + 1`, and a missing series is zero.

    Args:
        instances: Series with native paths.
        shape: Grid height and width.
        names: Path field names to build.
        options: Field options by name, as in `Loading.options`.
        plot_box: Plot area `(left, top, right, bottom)` in grid pixels.
        slots: Number of series slots, at least the largest series id. None
            uses the largest series id.

    Returns:
        The requested fields keyed by name. `centerline` is `(S, h, w)`,
        `landmark_heatmap` `(S, 4, h, w)`, and the dense fields follow
        `nearest_segments`. The dense fields come first, by radius group in
        the order of each group's alphabetically first field and in
        `DENSE_FIELDS` order within a group, then `centerline` and
        `landmark_heatmap`, whatever the order of `names`.
    """
    requested = set(names)
    ordered = (
        *sorted(requested & set(DENSE_FIELDS)),
        *(name for name in ("centerline", "landmark_heatmap") if name in requested),
    )
    return {
        name: field
        for name, field, _ in path_fields(
            instances, shape, ordered, options, plot_box=plot_box, slots=slots
        )
    }


def path_fields(
    instances: list[Instance],
    shape: tuple[int, int],
    names: Iterable[str],
    options: Mapping[str, Options],
    *,
    plot_box: Box,
    slots: int | None = None,
    distances: bool = False,
) -> Iterator[tuple[str, Array, Array | None]]:
    """Build the requested path fields on a grid, one radius group at a time.

    Fields with the same radius share one projection. The groups follow the
    order in which their first field appears in `names`. `centerline` and
    `landmark_heatmap` have no radius and form one group, built in that order.
    A dense group yields its fields in `DENSE_FIELDS` order. The grid, options,
    and slots are as in `path_maps`.

    Args:
        instances: Series with native paths.
        shape: Grid height and width.
        names: Path field names to build. Pass a sequence for a defined order.
        options: Field options by name, as in `Loading.options`.
        plot_box: Plot area `(left, top, right, bottom)` in grid pixels.
        slots: Number of series slots, at least the largest series id. None
            uses the largest series id.
        distances: Whether to give `offset` and `tangent` the distance field at
            their radius, which `path_supervision` needs.

    Yields:
        Each field's name and array, then the distance at the field's radius for
        `offset` and `tangent` when `distances` is true, and None otherwise.
    """
    if slots is None:
        slots = max((item.id for item in instances), default=0)
    groups: dict[float | None, list[str]] = {}
    for name in dict.fromkeys(names):
        radius = (
            required_option(option_of(options, name, MapOptions).radius, name, "radius")
            if name in DENSE_FIELDS
            else None
        )
        groups.setdefault(radius, []).append(name)
    for radius, group in groups.items():
        if radius is None:
            if "centerline" in group:
                centerline = centerline_raster(instances, shape, plot_box, slots=slots)
                yield "centerline", centerline, None
            if "landmark_heatmap" in group:
                sigma = required_option(
                    option_of(options, "landmark_heatmap", MapOptions).sigma,
                    "landmark_heatmap",
                    "sigma",
                )
                landmark_rows = landmark_fields(instances, shape)[1]
                raster = np.zeros((slots, *shape), dtype=landmark_rows.dtype)
                raster[: len(landmark_rows)] = landmark_rows
                yield "landmark_heatmap", landmark_heatmaps(raster, shape, sigma), None
        else:
            yield from _dense_group(instances, shape, radius, group, options, distances)


def _dense_group(
    instances: list[Instance],
    shape: tuple[int, int],
    radius: float,
    names: Collection[str],
    options: Mapping[str, Options],
    distances: bool,
) -> Iterator[tuple[str, Array, Array | None]]:
    """Build the dense fields that share a radius with one projection.

    The projection and its distance end with this generator, so no array outlives
    the consumer's use of the last field.

    Yields:
        Each field in `DENSE_FIELDS` order, with the distance field for `offset`
        and `tangent` when `distances` is true, and None otherwise.
    """
    steps = (
        required_option(
            option_of(options, "affinity", MapOptions).steps, "affinity", "steps"
        )
        if "affinity" in names
        else ()
    )
    wanted = set(names)
    keep = distances and not wanted.isdisjoint(_NEEDS_DISTANCE)
    built = nearest_segments(
        instances,
        shape,
        radius,
        steps,
        requested=(wanted | {"distance"}) if keep else wanted,
    )
    for name, field in built.items():
        if name in wanted:
            yield (
                name,
                field,
                built["distance"] if name in _NEEDS_DISTANCE and keep else None,
            )


def path_supervision(
    name: str,
    array: Array,
    valid: Array,
    *,
    stride: int,
    distance: Array | None,
    steps: tuple[tuple[int, int], ...],
    empty: EmptyPolicy | None,
    present: Array,
) -> Array:
    """Mark where a path field is supervised.

    Every field is limited to grid cells with a valid pixel. `distance` needs a
    finite value, `offset` and `tangent` a finite `distance` at the cell, and
    `affinity` both cells of the step. `landmark_heatmap` supervises channels
    with a peak, and with `empty="negative"` every channel. Per-series fields
    are also limited to the slots that hold a series.

    Args:
        name: Path field name.
        array: The field at its output stride.
        valid: Valid pixels of the output image, shape `(H, W)`.
        stride: Output stride of `array` in pixels.
        distance: The distance field on the same grid, needed by `offset` and
            `tangent`.
        steps: Affinity steps as `(dx, dy)` in grid pixels, one per channel.
        empty: Heatmap policy for a channel without a keypoint.
        present: Slots that hold a series, one flag for each slot of `array`.

    Returns:
        Boolean mask with the shape of `array`.

    Raises:
        ValueError: `array` is not the stride grid of `valid`, `present` has the
            wrong length, `distance` is missing, or the name is not a path field.
    """
    grid = downsample(valid, stride, reduce="any")
    series = name in SERIES_MAPS
    cells = array.shape[-2:] if series else array.shape[:2]
    if grid.shape != tuple(cells):
        raise ValueError(
            f"{name} at stride {stride} needs a {grid.shape[0]} x {grid.shape[1]} "
            f"grid, not {cells[0]} x {cells[1]}"
        )
    if not series:
        return _dense_support(name, array, grid, distance, steps)
    if present.shape != array.shape[:1]:
        raise ValueError(
            f"{name} has {array.shape[0]} series slots, "
            f"but present has {present.shape[0]} flags"
        )
    mask = present[:, None, None] & grid
    if name == "centerline":
        return mask
    if name != "landmark_heatmap":
        raise ValueError(f"{name} is not a path field")
    peaked = (array > 0).any(axis=(-2, -1))
    channels = np.ones_like(peaked) if empty == "negative" else peaked
    return channels[..., None, None] & mask[:, None]


def _dense_support(
    name: str,
    array: Array,
    grid: Array,
    distance: Array | None,
    steps: tuple[tuple[int, int], ...],
) -> Array:
    """Mark the supervised cells of a dense path field.

    Args:
        name: Dense path field: `distance`, `offset`, `tangent`,
            `field_instance`, or `affinity`.
        array: The field on its grid, with rows and columns first.
        grid: `(rows, cols)` bool mask of the grid cells that show the chart.
        distance: Distance to the nearest path on the same grid, which
            `offset` and `tangent` read. None when it was not built.
        steps: `(dx, dy)` neighbor offsets in grid cells, which `affinity`
            reads.

    Returns:
        A bool array. It is `(rows, cols)` for `distance` and `field_instance`
        and has the shape of `array` for `offset`, `tangent`, and `affinity`.

    Raises:
        ValueError: `offset` or `tangent` has no `distance` or a `distance`
            whose shape is not the grid's, or the name is not a dense path
            field.
    """
    if name == "distance":
        return np.isfinite(array) & grid
    if name == "field_instance":
        return grid
    if name == "affinity":
        return _affinity_support(grid, steps)
    if name not in _NEEDS_DISTANCE:
        raise ValueError(f"{name} is not a path field")
    if distance is None or distance.shape != grid.shape:
        raise ValueError(f"{name} needs distance on the same grid")
    return (np.isfinite(distance) & grid)[..., None] & np.ones(array.shape, bool)


def _affinity_support(grid: Array, steps: tuple[tuple[int, int], ...]) -> Array:
    """Mark the cells whose step lands on a valid cell as well.

    Args:
        grid: `(rows, cols)` bool mask of the grid cells that show the chart.
        steps: `(dx, dy)` neighbor offsets in grid cells.

    Returns:
        Boolean array in row, column, and step order.
    """
    mask = np.zeros((*grid.shape, len(steps)), dtype=bool)
    for index, step in enumerate(steps):
        slices = step_slices(step, grid.shape)
        if slices is not None:
            cells, landed = slices
            mask[(*cells, index)] = grid[cells] & grid[landed]
    return mask
