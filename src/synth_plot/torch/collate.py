"""Pad prepared charts of one split into a batch of the fields that it loads.

Pass `Collate` to a `DataLoader` as the collation function of `Prepared`
items. Every chart sits at the top left of the batch canvas. Padding goes on
the bottom and right, and the loss never counts it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, overload

import numpy as np
import torch
from msgspec import Struct
from msgspec.structs import replace

from ..loading.definition import (
    INK_FIELDS,
    PATH_FIELDS,
    SERIES_MAPS,
    Loading,
    MapOptions,
    option_of,
)
from ..loading.geometry import Transform
from ..loading.prepare import FieldMap, Item, SourceRef
from ..loading.records import BoxRecord, KeypointRecord, PointRecord
from ..sample.coordinates import Coordinates
from ..sample.types import Array
from . import types as batch_types

_DENSE_FIELDS = frozenset((*INK_FIELDS, *PATH_FIELDS))
_DTYPES: dict[str, type[np.generic]] = {
    "b": np.bool_,
    "i": np.int64,
    "u": np.int64,
    "f": np.float32,
}


class FieldTensor(NamedTuple):
    """One dense field at one stride, with the cells the loss may use."""

    target: batch_types._FieldTarget
    supervised: batch_types._FieldSupervised


class KeypointBatch(NamedTuple):
    """Endpoints and extrema of the series of each chart."""

    keypoints: batch_types._Keypoints
    present: batch_types._KeypointPresent
    visible: batch_types._KeypointVisible
    series: batch_types._KeypointSeries
    kind: batch_types._KeypointKind


class PointBatch(NamedTuple):
    """Observed curve points per series slot, with the links between them."""

    points: batch_types._Points
    valid: batch_types._PointValid
    links: batch_types._PointLinks


class BoxBatch(NamedTuple):
    """Labelled chart element boxes of each chart."""

    boxes: batch_types._Boxes
    labels: batch_types._BoxLabels
    present: batch_types._BoxPresent
    in_frame: batch_types._BoxInFrame
    series: batch_types._BoxSeries


type BatchField = (
    dict[int, FieldTensor]
    | KeypointBatch
    | PointBatch
    | BoxBatch
    | torch.Tensor
    | list[Coordinates]
)


type ChartField = (
    dict[int, FieldTensor]
    | KeypointBatch
    | PointBatch
    | BoxBatch
    | torch.Tensor
    | Coordinates
)
type SeriesField = dict[int, FieldTensor] | PointBatch


class BatchFields[T](dict[str, T]):
    """Fields of a batch or one of its charts by name. A missing field names the split.

    Attributes:
        split: Split whose fields the batch holds.
    """

    def __init__(self, split: str, fields: Mapping[str, T]) -> None:
        """Hold the fields that a split loads.

        Args:
            split: Split whose fields the batch holds.
            fields: Fields in request order, then `series_present`.
        """
        super().__init__(fields)
        self.split = split

    def __missing__(self, name: str) -> T:
        """Reject a field that the split does not load.

        Raises:
            KeyError: Always, naming the split, the field, and the fields that
                the batch holds.
        """
        held = f"holds {', '.join(self)}" if self else "holds no fields"
        raise KeyError(
            f"The {self.split} split does not load {name!r}. Its batch {held}"
        )


class Batch(Struct):
    """Charts of one split on one padded canvas, with the fields that it loads.

    A dense field is a table of `FieldTensor` keyed by stride. `keypoints`,
    `points`, and `boxes` are `KeypointBatch`, `PointBatch`, and `BoxBatch`
    in their frames, as float64 until `to` casts them. `plot_box` is an
    (N, 4) float64 tensor,
    `coordinates` a list of output-pixel `Coordinates`, and `series_present`
    an (N, S) bool tensor.
    """

    split: batch_types._Split
    image: batch_types._Image
    valid: batch_types._Valid
    transform: batch_types._Transforms[Transform]
    source: batch_types._Sources[SourceRef]
    fields: batch_types._Fields[BatchField]

    def __len__(self) -> int:
        """Return the number of charts.

        Returns:
            The batch size.
        """
        return len(self.image)

    @overload
    def __getitem__(self, key: int) -> Chart: ...

    @overload
    def __getitem__(self, key: slice) -> Batch: ...

    def __getitem__(self, key: int | slice) -> Chart | Batch:
        """Select one chart, or a run of charts, without copying.

        Every tensor of the result is a view of the batch tensor, on its
        device. A chart keeps the batch's padded size, so use
        `Chart.unpadded()` to crop it. Records in the `canvas` frame stay
        relative to the batch canvas.

        Args:
            key: A chart index, negative from the end, or a slice with a
                positive step.

        Returns:
            A `Chart` for an index, without the leading N axis. A `Batch` of
            the same split and fields for a slice, like tensor slicing.

        Raises:
            IndexError: The index is out of range.
        """
        if isinstance(key, slice):
            return replace(
                self,
                image=self.image[key],
                valid=self.valid[key],
                transform=self.transform[key],
                source=self.source[key],
                fields=BatchFields(
                    self.split,
                    {
                        name: _mapped(value, lambda tensor: tensor[key], _item(key))
                        for name, value in self.fields.items()
                    },
                ),
            )
        row = range(len(self))[key]
        return Chart(
            self.image[row],
            self.valid[row],
            self.transform[row],
            self.source[row],
            BatchFields(
                self.split,
                {
                    name: _mapped(value, lambda tensor: tensor[row], _item(row))
                    for name, value in self.fields.items()
                },
            ),
        )

    def to(
        self,
        device: torch.device | str,
        non_blocking: bool = False,
        *,
        coordinates: torch.dtype | None = None,
    ) -> Batch:
        """Move every tensor to a device.

        The record coordinates, which are the batch's only float64 tensors,
        take the `coordinates` dtype. Images, masks, dense fields, and
        integer tensors keep their dtypes.

        Args:
            device: Device to move the tensors to.
            non_blocking: Copy asynchronously when the source is pinned.
            coordinates: Floating dtype of the keypoints, points, boxes, and
                plot boxes. None keeps float64, except on MPS, which has no
                float64 and gets float32.

        Returns:
            A batch with its tensors on the device.

        Raises:
            ValueError: `coordinates` is not a floating dtype.
        """
        if coordinates is not None and not coordinates.is_floating_point:
            raise ValueError(f"coordinates needs a floating dtype, not {coordinates}")
        target = torch.device(device)
        if coordinates is None:
            coordinates = torch.float32 if target.type == "mps" else torch.float64
        return self._map(
            lambda tensor: tensor.to(
                target,
                dtype=coordinates if tensor.dtype == torch.float64 else tensor.dtype,
                non_blocking=non_blocking,
            )
        )

    def pin_memory(self) -> Batch:
        """Pin every tensor for PyTorch's data loader.

        Returns:
            A batch with its tensors in pinned memory.
        """
        return self._map(lambda tensor: tensor.pin_memory())

    def _map(self, apply: Callable[[torch.Tensor], torch.Tensor]) -> Batch:
        """Apply a tensor operation to every tensor of the batch.

        Returns:
            A batch of the results, sharing the lists of the batch.
        """
        return replace(
            self,
            image=apply(self.image),
            valid=apply(self.valid),
            fields=BatchFields(
                self.split,
                {
                    name: _mapped(value, apply, _same)
                    for name, value in self.fields.items()
                },
            ),
        )


class SeriesView(NamedTuple):
    """One present series of a chart, gathered from every per-series field."""

    slot: batch_types._SeriesSlot
    fields: batch_types._SeriesFields[SeriesField]
    keypoints: batch_types._SeriesKeypoints[KeypointBatch]


class Chart(Struct):
    """One chart of a batch, as views without the leading N axis.

    It has the batch's field access and padded size. Records in the `canvas`
    frame stay relative to the batch canvas, also after `unpadded()`, which
    crops only the images and the dense fields.
    """

    image: batch_types._ChartImage
    valid: batch_types._ChartValid
    transform: batch_types._ChartTransform[Transform]
    source: batch_types._ChartSource[SourceRef]
    fields: batch_types._ChartFields[ChartField]

    @property
    def series(self) -> tuple[SeriesView, ...]:
        """Gather the present series, in slot order.

        Each view holds the `[slot]` slice of every loaded per-series map at
        every stride and the slot's `points` row, as views. Its keypoints are
        the present ones whose `series` is the slot.

        Returns:
            One view per slot that `series_present` marks, none for an empty
            chart.

        Raises:
            KeyError: The split loads no fields, so there are no series slots.
        """
        present = _of(self.fields["series_present"], torch.Tensor)
        keypoints = self.fields.get("keypoints")
        views = []
        for slot in present.nonzero().flatten().tolist():
            fields: dict[str, SeriesField] = {}
            for name, value in self.fields.items():
                if name == "points" and isinstance(value, PointBatch):
                    fields[name] = PointBatch(*(row[slot] for row in value))
                elif name in SERIES_MAPS and isinstance(value, dict):
                    fields[name] = {
                        stride: FieldTensor(field.target[slot], field.supervised[slot])
                        for stride, field in value.items()
                    }
            views.append(
                SeriesView(
                    slot,
                    fields,
                    _series_keypoints(keypoints, slot)
                    if isinstance(keypoints, KeypointBatch)
                    else None,
                )
            )
        return tuple(views)

    def unpadded(self) -> Chart:
        """Crop the images and dense fields to the chart's own region.

        The image and `valid` keep its height and width, and each dense field
        at stride `s` keeps ceil(height / s) by ceil(width / s) cells. Records
        and `series_present` are unchanged, so records in the `canvas` frame
        stay relative to the batch canvas. The result holds views.

        Returns:
            A chart cropped to `transform.warp.size`.
        """
        width, height = self.transform.warp.size
        return replace(
            self,
            image=self.image[:, :height, :width],
            valid=self.valid[:height, :width],
            fields=BatchFields(
                self.source.split,
                {
                    name: _cropped(name, value, (height, width))
                    for name, value in self.fields.items()
                },
            ),
        )


class Collate:
    """Pad charts prepared for one split into a `Batch`. It pickles.

    Attributes:
        loading: Loader definition that prepared the charts.
        split: Split that the charts were prepared for.
        definition: Fingerprint of `loading`, which every item must carry.
    """

    def __init__(self, loading: Loading, split: str) -> None:
        """Bind a definition to a split.

        Args:
            loading: Loader definition that prepared the charts.
            split: Split that the charts were prepared for.
        """
        self.loading = loading
        self.split = split
        self.definition = loading.fingerprint()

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
                    f"Collate for the {self.split} split got a chart prepared "
                    f"for the {item.source.split} split"
                )
            if item.definition != self.definition:
                raise ValueError(
                    f"Cannot collate chart {item.source.sample_id!r}: it was "
                    f"prepared by definition {item.definition}, not "
                    f"{self.definition}"
                )
        names = self.loading.split_fields(self.split)
        geometry = self.loading.split_geometry(self.split)
        canvas = _canvas(items, geometry.pad_multiple, self._largest_stride(names))
        width, height = canvas
        return Batch(
            self.split,
            _images(items, (height, width), geometry.fill),
            _padded([item.valid for item in items], (height, width), np.bool_),
            [item.transform for item in items],
            [item.source for item in items],
            BatchFields(
                self.split, self._fields(items, names, canvas) if names else {}
            ),
        )

    def _largest_stride(self, names: Sequence[str]) -> int:
        """Return the largest stride of the requested dense fields.

        Returns:
            The stride, or 1 without dense fields.
        """
        return max(
            (
                stride
                for name in names
                if name in _DENSE_FIELDS
                for stride in option_of(self.loading.options, name, MapOptions).strides
            ),
            default=1,
        )

    def _encoded(self, item: Item, canvas: tuple[int, int]) -> dict[str, object]:
        """Encode one chart's records for the batch canvas.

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

    def _fields(
        self, items: Sequence[Item], names: Sequence[str], canvas: tuple[int, int]
    ) -> dict[str, BatchField]:
        """Stack each requested field, then `series_present`.

        Returns:
            The fields in request order.
        """
        width, height = canvas
        present = [item.series_present for item in items]
        encoded = [self._encoded(item, canvas) for item in items]
        fields: dict[str, BatchField] = {}
        for name in names:
            if name in _DENSE_FIELDS:
                fields[name] = {
                    stride: _dense(
                        name,
                        [item.maps[name][stride] for item in items],
                        present,
                        (math.ceil(height / stride), math.ceil(width / stride)),
                    )
                    for stride in option_of(
                        self.loading.options, name, MapOptions
                    ).strides
                }
            else:
                fields[name] = _record(name, [row[name] for row in encoded], present)
        fields["series_present"] = _ragged(present, np.bool_)
        return fields


def _canvas(items: Sequence[Item], multiple: int, stride: int) -> tuple[int, int]:
    """Return the batch canvas for charts placed at its top left.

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

    Returns:
        The smallest multiple of `step` that is at least `value`.
    """
    return -(-value // step) * step


def _images(
    items: Sequence[Item], size: tuple[int, int], fill: tuple[int, int, int]
) -> torch.Tensor:
    """Place each chart's image at the top left of a canvas of the fill colour.

    Returns:
        An (N, 3, H, W) uint8 tensor.
    """
    images = np.empty((len(items), 3, *size), dtype=np.uint8)
    images[...] = np.asarray(fill, dtype=np.uint8)[:, None, None]
    for row, item in enumerate(items):
        height, width = item.valid.shape
        images[row, :, :height, :width] = item.image.transpose(2, 0, 1)
    return torch.from_numpy(images)


def _dense(
    name: str,
    fields: Sequence[FieldMap],
    present: Sequence[Array],
    grid: tuple[int, int],
) -> FieldTensor:
    """Pad one dense field at one stride to the canvas grid and the batch series.

    Returns:
        The target, zero wherever it is not supervised, and its supervision.

    Raises:
        ValueError: The field has no batch dtype, or a chart's series slots
            disagree with its `series_present`.
    """
    first = fields[0].target
    dtype = _DTYPES.get(first.dtype.kind)
    if dtype is None:
        raise ValueError(f"{name} has dtype {first.dtype}, which a batch cannot hold")
    targets = [field.target for field in fields]
    if name in SERIES_MAPS:
        _check_series(name, targets, present)
        shape = (max(map(len, present)), *first.shape[1:-2], *grid)
    else:
        shape = (*grid, *first.shape[2:])
    supervised = _padded([field.supervised for field in fields], shape, np.bool_)
    target = _padded(targets, shape, dtype)
    return FieldTensor(target.masked_fill_(~supervised, 0), supervised)


def _record(name: str, values: list[object], present: Sequence[Array]) -> BatchField:
    """Stack one encoded record field of each chart.

    Returns:
        A keypoint, point, or box batch, the (N, 4) plot box, or the list of
        coordinates.
    """
    if name == "coordinates":
        return [_of(value, Coordinates) for value in values]
    if name == "plot_box":
        plot_boxes = [_of(value, np.ndarray) for value in values]
        return torch.from_numpy(np.stack(plot_boxes).astype(np.float64, copy=False))
    if name == "keypoints":
        keypoints = [_of(value, KeypointRecord) for value in values]
        return KeypointBatch(
            _ragged([record.keypoints for record in keypoints], np.float64),
            _ragged([record.present for record in keypoints], np.bool_),
            _ragged([record.visible for record in keypoints], np.bool_),
            _ragged([record.series for record in keypoints], np.int64, fill=-1),
            _ragged([record.kind for record in keypoints], np.int64, fill=-1),
        )
    if name == "points":
        points = [_of(value, PointRecord) for value in values]
        _check_series(name, [record.points for record in points], present)
        return PointBatch(
            _ragged([record.points for record in points], np.float64),
            _ragged([record.valid for record in points], np.bool_),
            _ragged([record.links for record in points], np.bool_),
        )
    records = [_of(value, BoxRecord) for value in values]
    return BoxBatch(
        _ragged([record.boxes for record in records], np.float64),
        _ragged([record.labels for record in records], np.int64, fill=-1),
        _ragged([record.present for record in records], np.bool_),
        _ragged([record.in_frame for record in records], np.bool_),
        _ragged([record.series for record in records], np.int64, fill=-1),
    )


def _check_series(name: str, arrays: Sequence[Array], present: Sequence[Array]) -> None:
    """Check that each chart's per-series array has one row per series slot.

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

    Returns:
        An (N, *shape) tensor with `fill` in the padding. It shares no memory
        with the arrays.
    """
    output = np.full((len(arrays), *shape), fill, dtype=dtype)
    for row, array in enumerate(arrays):
        output[row][tuple(slice(size) for size in array.shape)] = array
    return torch.from_numpy(output)


def _of[T](value: object, kind: type[T]) -> T:
    """Narrow an encoded record field to its type.

    Returns:
        The value.

    Raises:
        TypeError: The value is not a `kind`.
    """
    if not isinstance(value, kind):
        raise TypeError(f"Expected {kind.__name__}, not {type(value).__name__}")
    return value


def _same(coordinates: list[Coordinates]) -> list[Coordinates]:
    """Keep the coordinates of every chart.

    Returns:
        The list.
    """
    return coordinates


@overload
def _item[T](key: int) -> Callable[[list[T]], T]: ...


@overload
def _item[T](key: slice) -> Callable[[list[T]], list[T]]: ...


def _item[T](key: int | slice) -> Callable[[list[T]], T | list[T]]:
    """Pick the entries of the selected charts from a list of one per chart.

    Returns:
        A function that takes the list.
    """
    return lambda values: values[key]


def _mapped[T](
    value: BatchField,
    apply: Callable[[torch.Tensor], torch.Tensor],
    pick: Callable[[list[Coordinates]], T],
) -> dict[int, FieldTensor] | KeypointBatch | PointBatch | BoxBatch | torch.Tensor | T:
    """Apply a tensor operation to the tensors of one field.

    Returns:
        The field with each tensor replaced. A list of coordinates goes through
        `pick`.
    """
    if isinstance(value, torch.Tensor):
        return apply(value)
    if isinstance(value, dict):
        return {
            stride: FieldTensor(apply(field.target), apply(field.supervised))
            for stride, field in value.items()
        }
    if isinstance(value, list):
        return pick(value)
    return type(value)._make(map(apply, value))


def _series_keypoints(keypoints: KeypointBatch, slot: int) -> KeypointBatch:
    """Keep the present keypoints of one series slot.

    Returns:
        The rows of each keypoint tensor whose `series` is the slot.
    """
    keep = (keypoints.series == slot) & keypoints.present
    return KeypointBatch(*(tensor[keep] for tensor in keypoints))


def _cropped(name: str, value: ChartField, size: tuple[int, int]) -> ChartField:
    """Crop a dense field of one chart at each stride to the chart's size.

    Args:
        name: Field name, which gives the layout of its target.
        value: The field. Only a dense one is cropped.
        size: The chart's (height, width) in output pixels.

    Returns:
        The field with ceil(height / s) by ceil(width / s) cells, or the field
        itself when it is not dense.
    """
    if not isinstance(value, dict):
        return value
    height, width = size
    cropped = {}
    for stride, field in value.items():
        rows, cols = -(-height // stride), -(-width // stride)
        if name in SERIES_MAPS:
            cropped[stride] = FieldTensor(
                field.target[..., :rows, :cols], field.supervised[..., :rows, :cols]
            )
        else:
            cropped[stride] = FieldTensor(
                field.target[:rows, :cols], field.supervised[:rows, :cols]
            )
    return cropped
