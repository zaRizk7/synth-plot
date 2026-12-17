"""Batch records of padded charts, with chart and series selection.

`Batch` holds the charts of one split on one padded canvas, as `Collate`
builds it. Index it for a `Chart`, slice it for a smaller `Batch`, and read a
chart's present series with `Chart.series`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import NamedTuple, Never, overload

import torch
from msgspec import Struct, field
from msgspec.structs import replace

from ..loading.definition import SERIES_MAPS
from ..loading.geometry import Transform
from ..loading.records import SourceRef
from ..sample.coordinates import Coordinates
from . import types as batch_types
from .types import BatchField, ChartField, SeriesField


class FieldTensor(NamedTuple):
    """One dense field at one stride, with the cells the loss may use."""

    target: batch_types._FieldTarget
    valid: batch_types._FieldValid
    stride: batch_types._FieldStride


class KeypointBatch(NamedTuple):
    """Endpoints and extrema of the series of each chart.

    A `Batch` holds one row of keypoints per chart. A `Chart` holds its row
    without the N axis, and a `SeriesView` holds only the present keypoints of
    its slot.
    """

    keypoints: batch_types._Keypoints
    present: batch_types._KeypointPresent
    visible: batch_types._KeypointVisible
    series: batch_types._KeypointSeries
    kind: batch_types._KeypointKind


class PointBatch(NamedTuple):
    """Observed curve points per series slot, with the links between them.

    A `Batch` holds one set of slots per chart. A `Chart` drops the N axis,
    and a `SeriesView` also drops the S axis to hold one series' row.
    """

    points: batch_types._Points
    valid: batch_types._PointValid
    links: batch_types._PointLinks


class BoxBatch(NamedTuple):
    """Labeled chart element boxes of each chart.

    A `Batch` holds one list of boxes per chart, and a `Chart` holds its list
    without the N axis.
    """

    boxes: batch_types._Boxes
    labels: batch_types._BoxLabels
    present: batch_types._BoxPresent
    in_frame: batch_types._BoxInFrame
    series: batch_types._BoxSeries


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

    def __missing__(self, name: str) -> Never:
        """Reject a field that the split does not load.

        Args:
            name: Field name that the batch does not hold.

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

    Every tensor has a leading N axis, one row per chart. The record
    coordinates start as float64, and `to` converts them.
    """

    split: batch_types._Split
    image: batch_types._Image
    valid: batch_types._Valid
    transform: batch_types._Transforms[Transform]
    source: batch_types._Sources[SourceRef]
    fields: batch_types._Fields[BatchFields[BatchField]]
    mask_instance_valid: batch_types._MaskInstanceValid = field(default_factory=dict)
    definition_fingerprint: batch_types._DefinitionFingerprint = None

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
                mask_instance_valid=_map_mask_flags(
                    self.mask_instance_valid, lambda tensor: tensor[key]
                ),
                fields=BatchFields(
                    self.split,
                    {
                        name: _mapped(
                            name, value, lambda tensor: tensor[key], _item(key)
                        )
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
                    name: _mapped(name, value, lambda tensor: tensor[row], _item(row))
                    for name, value in self.fields.items()
                },
            ),
            _map_mask_flags(self.mask_instance_valid, lambda tensor: tensor[row]),
            self.definition_fingerprint,
        )

    def to(
        self,
        device: torch.device | str,
        non_blocking: bool = False,
        *,
        coordinates: torch.dtype | None = None,
    ) -> Batch:
        """Move every tensor to a device.

        The record coordinates take the `coordinates` dtype every time, so a
        batch cast once can be cast again. They are the `keypoints` of
        `keypoints`, the `points` of `points`, the `boxes` of `boxes`, and
        `plot_box`. Images, masks, dense fields, and the other record tensors
        keep their dtypes.

        Args:
            device: Device to move the tensors to.
            non_blocking: Copy asynchronously when the source is pinned.
            coordinates: Floating dtype of the record coordinates. None keeps
                their current dtype, float64 after collation, except on MPS,
                which has no float64 and gets float32. Float64 on MPS raises.

        Returns:
            A batch with its tensors on the device.

        Raises:
            ValueError: `coordinates` is not a floating dtype, or is float64
                for an MPS device. The batch is not moved.
        """
        if coordinates is not None and not coordinates.is_floating_point:
            raise ValueError(f"coordinates needs a floating dtype, not {coordinates}")
        target = torch.device(device)
        if target.type == "mps":
            if coordinates == torch.float64:
                raise ValueError(
                    "coordinates=torch.float64 is not supported on MPS, which has "
                    "no float64. Use torch.float32 or None"
                )
            coordinates = coordinates or torch.float32
        return self._map(
            lambda tensor: tensor.to(target, non_blocking=non_blocking),
            lambda tensor: tensor.to(
                target, dtype=coordinates or tensor.dtype, non_blocking=non_blocking
            ),
        )

    def pin_memory(self) -> Batch:
        """Pin every tensor for PyTorch's data loader.

        Returns:
            A batch with its tensors in pinned memory.
        """
        return self._map(lambda tensor: tensor.pin_memory())

    def _map(
        self,
        apply: Callable[[torch.Tensor], torch.Tensor],
        coordinates: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> Batch:
        """Apply a tensor operation to every tensor of the batch.

        Args:
            apply: Operation for every tensor.
            coordinates: Operation for the record coordinates, or None to use
                `apply`.

        Returns:
            A batch of the results, sharing the lists of the batch.
        """
        return replace(
            self,
            image=apply(self.image),
            valid=apply(self.valid),
            mask_instance_valid=_map_mask_flags(self.mask_instance_valid, apply),
            fields=BatchFields(
                self.split,
                {
                    name: _mapped(name, value, apply, _same, coordinates)
                    for name, value in self.fields.items()
                },
            ),
        )


class SeriesView(NamedTuple):
    """One present series of a chart, gathered from every per-series field.

    Its per-series fields drop the chart's N and S axes. Its keypoints keep
    only the present rows of the series.
    """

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
    fields: batch_types._ChartFields[BatchFields[ChartField]]
    mask_instance_valid: batch_types._MaskInstanceValid = field(default_factory=dict)
    definition_fingerprint: batch_types._DefinitionFingerprint = None

    @property
    def series(self) -> tuple[SeriesView, ...]:
        """Gather the present series, in slot order.

        Each view holds the `[slot]` slice of every loaded per-series map at
        every stride and the slot's `points` row, as views. Its keypoints are
        the present ones whose `series` is the slot.

        Returns:
            One view per slot that `series_present` marks. An empty tuple for
            a chart without present series, which differs from the `None` of
            `SeriesView.keypoints`, a field that the split does not load.

        Raises:
            KeyError: The split loads no fields, so there are no series slots.
            TypeError: `series_present` is not a tensor.
        """
        present = self.fields["series_present"]
        if not isinstance(present, torch.Tensor):
            raise TypeError(f"series_present is {type(present).__name__}, not Tensor")
        keypoints = self.fields.get("keypoints")
        views = []
        for slot in present.nonzero().flatten().tolist():
            fields: dict[str, SeriesField] = {}
            for name, value in self.fields.items():
                if name == "points" and isinstance(value, PointBatch):
                    fields[name] = PointBatch(*(row[slot] for row in value))
                elif name in SERIES_MAPS and isinstance(value, FieldTensor):
                    fields[name] = _slot(value, slot)
                elif name in SERIES_MAPS and isinstance(value, dict):
                    fields[name] = {
                        stride: _slot(field, slot) for stride, field in value.items()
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


def _map_mask_flags(
    flags: batch_types._MaskInstanceValid,
    apply: Callable[[torch.Tensor], torch.Tensor],
) -> batch_types._MaskInstanceValid:
    """Apply a tensor operation once to each set of shared mask flags.

    Returns:
        A field and stride table with the same sharing as the input.
    """
    mapped: dict[int, torch.Tensor] = {}
    result: batch_types._MaskInstanceValid = {}
    for name, levels in flags.items():
        result[name] = {}
        for stride, tensor in levels.items():
            key = id(tensor)
            if key not in mapped:
                mapped[key] = apply(tensor)
            result[name][stride] = mapped[key]
    return result


def _same(coordinates: list[Coordinates]) -> list[Coordinates]:
    """Keep the coordinates of every chart.

    Args:
        coordinates: One `Coordinates` per chart.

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

    Args:
        key: Chart index or slice, as `Batch.__getitem__` takes it.

    Returns:
        A function that takes the list.
    """
    return lambda values: values[key]


_COORDINATES: dict[type[tuple[torch.Tensor, ...]], str] = {
    KeypointBatch: "keypoints",
    PointBatch: "points",
    BoxBatch: "boxes",
}


def _mapped[T](
    name: str,
    value: BatchField,
    apply: Callable[[torch.Tensor], torch.Tensor],
    pick: Callable[[list[Coordinates]], T],
    coordinates: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> (
    FieldTensor
    | dict[int, FieldTensor]
    | KeypointBatch
    | PointBatch
    | BoxBatch
    | torch.Tensor
    | T
):
    """Apply a tensor operation to the tensors of one field.

    Args:
        name: Field name. `plot_box` is a coordinate tensor.
        value: The field.
        apply: Operation for every tensor.
        pick: Selection of the entries of a list of coordinates.
        coordinates: Operation for the coordinates of a record field and for
            `plot_box`, or None to use `apply`.

    Returns:
        The field with each tensor replaced. A record keeps its own type, which
        may be a subclass of the record kind that names its coordinates. A list
        of coordinates goes through `pick`.
    """
    coordinate = coordinates or apply
    if isinstance(value, torch.Tensor):
        return coordinate(value) if name == "plot_box" else apply(value)
    if isinstance(value, FieldTensor):
        return _applied(value, apply)
    if isinstance(value, dict):
        return {stride: _applied(field, apply) for stride, field in value.items()}
    if isinstance(value, list):
        return pick(value)
    column = next(
        name for kind, name in _COORDINATES.items() if isinstance(value, kind)
    )
    return type(value)._make(
        coordinate(tensor) if label == column else apply(tensor)
        for label, tensor in zip(value._fields, value, strict=True)
    )


def _series_keypoints(keypoints: KeypointBatch, slot: int) -> KeypointBatch:
    """Keep the present keypoints of one series slot.

    Args:
        keypoints: One chart's keypoints, without the N axis.
        slot: Series slot, which is series ID `slot + 1`.

    Returns:
        The rows of each keypoint tensor whose `series` is the slot.
    """
    keep = (keypoints.series == slot) & keypoints.present
    return KeypointBatch(*(tensor[keep] for tensor in keypoints))


def _applied(
    field: FieldTensor, apply: Callable[[torch.Tensor], torch.Tensor]
) -> FieldTensor:
    """Apply a tensor operation to the target and the supervision of a field.

    Args:
        field: Dense field at one stride.
        apply: Operation for the target and the supervision.

    Returns:
        The field with its tensors replaced and its stride kept.
    """
    return FieldTensor(apply(field.target), apply(field.valid), field.stride)


def _slot(field: FieldTensor, slot: int) -> FieldTensor:
    """Select one series slot of a per-series field.

    Args:
        field: Per-series field of one chart, with the S axis first.
        slot: Series slot, which is series ID `slot + 1`.

    Returns:
        The `[slot]` view of the target and the supervision.
    """
    return FieldTensor(field.target[slot], field.valid[slot], field.stride)


def _cropped(name: str, value: ChartField, size: tuple[int, int]) -> ChartField:
    """Crop a dense field of one chart at each stride to the chart's size.

    Args:
        name: Field name, which gives the layout of its target.
        value: The field. Only a dense one is cropped.
        size: The chart's (height, width) in output pixels.

    Returns:
        The field with ceil(height / s) by ceil(width / s) cells at each of its
        strides, in the same form as `value`, or the field itself when it is
        not dense.
    """
    if isinstance(value, FieldTensor):
        return _crop(name, value, size)
    if isinstance(value, dict):
        return {stride: _crop(name, field, size) for stride, field in value.items()}
    return value


def _crop(name: str, field: FieldTensor, size: tuple[int, int]) -> FieldTensor:
    """Crop one dense field to the chart's size at the field's stride.

    Args:
        name: Field name, which gives the layout of its target.
        field: Dense field of one chart at one stride.
        size: The chart's (height, width) in output pixels, which is an array
            shape and not the (width, height) of `Warp.size`.

    Returns:
        A view with ceil(height / s) by ceil(width / s) cells.
    """
    height, width = size
    rows, cols = -(-height // field.stride), -(-width // field.stride)
    if name in SERIES_MAPS:
        return FieldTensor(
            field.target[..., :rows, :cols],
            field.valid[..., :rows, :cols],
            field.stride,
        )
    return FieldTensor(
        field.target[:rows, :cols], field.valid[:rows, :cols], field.stride
    )
