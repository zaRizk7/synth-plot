"""Pad prepared charts of one split into a batch of the fields that it loads.

Pass `Collate` to a `DataLoader` as the collation function of `Prepared`
items. Every chart sits at the top left of the batch canvas. Padding goes on
the bottom and right, and the loss never counts it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from ..loading.definition import (
    INK_FIELDS,
    MASK_INSTANCE_FIELDS,
    PATH_FIELDS,
    SERIES_MAPS,
    Loading,
    MapOptions,
    option_of,
)
from ..loading.records import BoxRecord, FieldMap, Item, KeypointRecord, PointRecord
from ..loading.types import EncodedField
from ..sample.coordinates import Coordinates
from ..sample.types import Array
from .batch import Batch, BatchFields, BoxBatch, FieldTensor, KeypointBatch, PointBatch
from .types import BatchField, _MaskInstanceValid

_DENSE_FIELDS = frozenset((*INK_FIELDS, *PATH_FIELDS))
_DTYPES: dict[str, type[np.generic]] = {
    "b": np.bool_,
    "i": np.int64,
    "u": np.int64,
    "f": np.float32,
}


class Collate:
    """Pad charts prepared for one split into a `Batch`. It pickles.

    Attributes:
        loading: Loader definition that prepared the charts.
        split: Split that the charts were prepared for.
        definition_fingerprint: Fingerprint of `loading`, which every item
            must carry.
    """

    def __init__(self, loading: Loading, split: str) -> None:
        """Bind a definition to a split.

        Args:
            loading: Loader definition that prepared the charts.
            split: Split that the charts were prepared for.
        """
        self.loading = loading
        self.split = split
        self.definition_fingerprint = loading.fingerprint()

    def __call__(self, items: Sequence[Item]) -> Batch:
        """Pad charts to one canvas and stack the fields that the split loads.

        The canvas is the largest chart, rounded up to a common multiple of
        the geometry's `pad_multiple` and the largest requested stride.
        Each dense field at stride `s` is padded to ceil(canvas / s), and its
        series axis to the most series slots in the batch. Its target is zero
        wherever it is not supervised. Records come from `Loading.encode` with
        the canvas, and padded entries are absent.

        Args:
            items: Charts prepared for this split, in batch order.

        Returns:
            The padded images and `valid`, the placements and sources, and the
            fields. Every tensor is a copy of the item arrays.

        Raises:
            ValueError: The batch is empty, a chart was prepared for another
                split or by another definition, a chart lacks a record that the split loads, or a
                per-series field and `series_present` disagree on the number
                of series slots of a chart.
        """
        if not items:
            raise ValueError("Cannot collate an empty batch")
        for item in items:
            if item.source.split != self.split:
                raise ValueError(
                    f"Cannot collate chart {item.source.sample_id!r}: it was "
                    f"prepared for the {item.source.split} split, not the "
                    f"{self.split} split"
                )
            if item.definition_fingerprint != self.definition_fingerprint:
                raise ValueError(
                    f"Cannot collate chart {item.source.sample_id!r}: it was "
                    f"prepared by definition {item.definition_fingerprint}, not "
                    f"{self.definition_fingerprint}"
                )
        names = self.loading.split_fields(self.split)
        geometry = self.loading.split_geometry(self.split)
        canvas = _canvas(items, geometry.pad_multiple, self._largest_stride(names))
        width, height = canvas
        fields = self._fields(items, names, canvas) if names else {}
        return Batch(
            self.split,
            _images(items, (height, width), geometry.fill),
            _padded([item.valid for item in items], (height, width), np.bool_),
            [item.transform for item in items],
            [item.source for item in items],
            BatchFields(self.split, fields),
            _mask_flags(items, fields),
            self.definition_fingerprint,
        )

    def _largest_stride(self, names: Sequence[str]) -> int:
        """Return the largest stride of the requested dense fields.

        Args:
            names: Names of the fields that the split loads. Records are
                skipped.

        Returns:
            The stride, or 1 without dense fields.
        """
        return max(
            (
                stride
                for name in names
                if name in _DENSE_FIELDS
                for stride in option_of(self.loading.options, name, MapOptions).levels
            ),
            default=1,
        )

    def _encoded(self, item: Item, canvas: tuple[int, int]) -> dict[str, EncodedField]:
        """Encode one chart's records for the batch canvas.

        Args:
            item: Chart prepared for this collator's split.
            canvas: Batch canvas as `(width, height)` in pixels.

        Returns:
            The record fields that the split loads.

        Raises:
            ValueError: The chart lacks a record or geometry that the split
                loads. The message names the chart.
        """
        try:
            return self.loading.encode(item, split=self.split, canvas=canvas)
        except ValueError as error:
            name = item.source.sample_id
            raise ValueError(f"Cannot collate chart {name!r}: {error}") from error

    def _level(
        self,
        name: str,
        items: Sequence[Item],
        present: Sequence[Array],
        canvas: tuple[int, int],
    ) -> FieldTensor | dict[int, FieldTensor]:
        """Stack one dense field at each of its strides.

        Args:
            name: Name of an ink or path field.
            items: Charts in batch order.
            present: Each chart's `series_present`, in batch order.
            canvas: Batch canvas as `(width, height)` in pixels.

        Returns:
            One `FieldTensor` for an integer `strides`, or a table keyed by
            stride in the array's order.
        """
        strides = option_of(self.loading.options, name, MapOptions).strides

        def stack(stride: int) -> FieldTensor:
            fields = [_field(item, name, stride) for item in items]
            return _dense(name, fields, present, canvas, stride)

        if isinstance(strides, int):
            return stack(strides)
        return {stride: stack(stride) for stride in strides}

    def _fields(
        self, items: Sequence[Item], names: Sequence[str], canvas: tuple[int, int]
    ) -> dict[str, BatchField]:
        """Stack each requested field, then `series_present`.

        Args:
            items: Charts in batch order.
            names: Names of the fields that the split loads.
            canvas: Batch canvas as `(width, height)` in pixels.

        Returns:
            The fields in request order.
        """
        present = [item.series_present for item in items]
        encoded = [self._encoded(item, canvas) for item in items]
        fields: dict[str, BatchField] = {}
        for name in names:
            if name in _DENSE_FIELDS:
                fields[name] = self._level(name, items, present, canvas)
            else:
                fields[name] = _record(name, [row[name] for row in encoded], present)
        fields["series_present"] = _ragged(present, np.bool_)
        return fields


def _mask_flags(
    items: Sequence[Item], fields: dict[str, BatchField]
) -> _MaskInstanceValid:
    """Build compact flags for per-series fields that share image support.

    A stride cell is valid if its block has any image support. Thus the
    existence of valid cells is the same on every stride.

    Returns:
        Flags shared by fields and strides, with false in padded series slots.
    """
    levels = {
        name: tuple(value) if isinstance(value, dict) else (value.stride,)
        for name, value in fields.items()
        if name in MASK_INSTANCE_FIELDS and isinstance(value, (FieldTensor, dict))
    }
    if not levels:
        return {}
    flags = _ragged(
        [item.series_present & item.valid.any() for item in items], np.bool_
    )
    return {name: dict.fromkeys(strides, flags) for name, strides in levels.items()}


def _field(item: Item, name: str, stride: int) -> FieldMap:
    """Return an item's dense field at one stride.

    Args:
        item: Prepared chart.
        name: Name of an ink or path field of the chart.
        stride: Stride to read when the field holds a table of levels. A field
            with one level ignores it.

    Returns:
        The field itself when the item holds one level, else its level at
        `stride`.
    """
    value = item.maps[name]
    return value if isinstance(value, FieldMap) else value[stride]


def _canvas(items: Sequence[Item], multiple: int, stride: int) -> tuple[int, int]:
    """Return the batch canvas for charts placed at its top left.

    Args:
        items: Charts in batch order. Each `valid` mask is `(height, width)`.
        multiple: The geometry's `pad_multiple`.
        stride: The largest stride of the requested dense fields.

    Returns:
        The largest chart's width and height, each rounded up to the least
        common multiple of `multiple` and `stride`.
    """
    step = math.lcm(multiple, stride)
    height = max(item.valid.shape[0] for item in items)
    width = max(item.valid.shape[1] for item in items)
    return _round_up(width, step), _round_up(height, step)


def _round_up(value: int, step: int) -> int:
    """Round a positive size up to a multiple of a step.

    Args:
        value: Size in pixels.
        step: Multiple to round up to.

    Returns:
        The smallest multiple of `step` that is at least `value`.
    """
    return -(-value // step) * step


def _images(
    items: Sequence[Item], shape: tuple[int, int], fill: tuple[int, int, int]
) -> torch.Tensor:
    """Place each chart's image at the top left of a canvas of the fill color.

    Args:
        items: Charts in batch order. Each image is `(H, W, 3)` uint8.
        shape: Canvas array shape as `(height, width)`. The image size is
            `(width, height)`.
        fill: Red, green, and blue values of the padding, from 0 to 255.

    Returns:
        An (N, 3, H, W) uint8 tensor.
    """
    images = np.empty((len(items), 3, *shape), dtype=np.uint8)
    images[...] = np.asarray(fill, dtype=np.uint8)[:, None, None]
    for row, item in enumerate(items):
        height, width = item.valid.shape
        images[row, :, :height, :width] = item.image.transpose(2, 0, 1)
    return torch.from_numpy(images)


def _dense(
    name: str,
    fields: Sequence[FieldMap],
    present: Sequence[Array],
    canvas: tuple[int, int],
    stride: int,
) -> FieldTensor:
    """Pad one dense field at one stride to the canvas grid and the batch series.

    Args:
        name: Field name, which selects the layout and names the field in
            errors.
        fields: Each chart's field at this stride, in batch order. A target is
            `(S, ..., h, w)` for a per-series field, else `(h, w, ...)`.
        present: Each chart's `series_present`, in batch order.
        canvas: Batch canvas as `(width, height)` in pixels.
        stride: Output stride of the grid, which has `ceil(height / stride)`
            rows and `ceil(width / stride)` columns.

    Returns:
        The target, zero wherever it is not supervised, its supervision, and
        the stride.

    Raises:
        ValueError: The field has no batch dtype, or a chart's series slots
            disagree with its `series_present`.
    """
    first = fields[0].target
    dtype = _DTYPES.get(first.dtype.kind)
    if dtype is None:
        raise ValueError(f"{name} has dtype {first.dtype}, which a batch cannot hold")
    targets = [field.target for field in fields]
    width, height = canvas
    grid = (math.ceil(height / stride), math.ceil(width / stride))
    if name in SERIES_MAPS:
        _check_series(name, targets, present)
        shape = (max(map(len, present)), *first.shape[1:-2], *grid)
    else:
        shape = (*grid, *first.shape[2:])
    valid = _padded([field.valid for field in fields], shape, np.bool_)
    target = _padded(targets, shape, dtype)
    return FieldTensor(target.masked_fill_(~valid, 0), valid, stride)


def _record(
    name: str, values: list[EncodedField], present: Sequence[Array]
) -> BatchField:
    """Stack one encoded record field of each chart.

    Args:
        name: Record field name: `keypoints`, `points`, `boxes`, `plot_box`,
            or `coordinates`.
        values: The field's encoded value for each chart, in batch order, with
            coordinates in the field's frame and format.
        present: Each chart's `series_present`, which checks the series rows of
            `points`.

    Returns:
        A keypoint, point, or box batch, the (N, 4) plot box, or the list of
        coordinates.
    """
    if name == "coordinates":
        return [_of(name, value, Coordinates) for value in values]
    if name == "plot_box":
        plot_boxes = [_of(name, value, np.ndarray) for value in values]
        return torch.from_numpy(np.stack(plot_boxes).astype(np.float64, copy=False))
    if name == "keypoints":
        keypoints = [_of(name, value, KeypointRecord) for value in values]
        return KeypointBatch(
            _ragged([record.keypoints for record in keypoints], np.float64),
            _ragged([record.present for record in keypoints], np.bool_),
            _ragged([record.visible for record in keypoints], np.bool_),
            _ragged([record.series for record in keypoints], np.int64, fill=-1),
            _ragged([record.kind for record in keypoints], np.int64, fill=-1),
        )
    if name == "points":
        points = [_of(name, value, PointRecord) for value in values]
        _check_series(name, [record.points for record in points], present)
        return PointBatch(
            _ragged([record.points for record in points], np.float64),
            _ragged([record.valid for record in points], np.bool_),
            _ragged([record.links for record in points], np.bool_),
        )
    records = [_of(name, value, BoxRecord) for value in values]
    return BoxBatch(
        _ragged([record.boxes for record in records], np.float64),
        _ragged([record.labels for record in records], np.int64, fill=-1),
        _ragged([record.present for record in records], np.bool_),
        _ragged([record.in_frame for record in records], np.bool_),
        _ragged([record.series for record in records], np.int64, fill=-1),
    )


def _check_series(name: str, arrays: Sequence[Array], present: Sequence[Array]) -> None:
    """Check that each chart's per-series array has one row per series slot.

    Args:
        name: Field name, used in the message.
        arrays: Each chart's array with the series slots on its first axis.
        present: Each chart's `series_present`, in the same order.

    Raises:
        ValueError: A chart's array and its `series_present` differ in length.
    """
    for array, slots in zip(arrays, present, strict=True):
        if len(array) != len(slots):
            raise ValueError(
                f"{name} has {len(array)} series slots, but its chart has "
                f"{len(slots)} in series_present"
            )


def _ragged(
    arrays: Sequence[Array], dtype: type[np.generic], *, fill: int = 0
) -> torch.Tensor:
    """Pad arrays of one rank to their largest extent on every axis.

    Args:
        arrays: One array per chart, all of the same rank.
        dtype: NumPy type of the result.
        fill: Value of the padding.

    Returns:
        An (N, ...) tensor with `fill` in the padding.
    """
    shapes = zip(*(array.shape for array in arrays), strict=True)
    return _padded(arrays, tuple(max(sizes) for sizes in shapes), dtype, fill=fill)


def _padded(
    arrays: Sequence[Array],
    shape: tuple[int, ...],
    dtype: type[np.generic],
    *,
    fill: int = 0,
) -> torch.Tensor:
    """Copy each array into the leading corner of its row of a new tensor.

    Args:
        arrays: One array per row, each no larger than `shape` on any axis.
        shape: Shape of one row, in array axis order (height before width).
        dtype: NumPy type of the result.
        fill: Value of the padding.

    Returns:
        An (N, *shape) tensor with `fill` in the padding. It shares no memory
        with the arrays.
    """
    output = np.full((len(arrays), *shape), fill, dtype=dtype)
    for row, array in enumerate(arrays):
        output[row][tuple(slice(size) for size in array.shape)] = array
    return torch.from_numpy(output)


def _of[T](name: str, value: object, kind: type[T]) -> T:
    """Narrow an encoded record field to its type.

    Args:
        name: Field name, used in the message.
        value: The encoded field of one chart.
        kind: The type that the field must have.

    Returns:
        The value.

    Raises:
        TypeError: The value is not a `kind`. The message names the field and
            both types.
    """
    if not isinstance(value, kind):
        raise TypeError(f"{name} is {type(value).__name__}, not {kind.__name__}")
    return value
