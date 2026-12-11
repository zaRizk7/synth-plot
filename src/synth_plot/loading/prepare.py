"""Prepare one chart as an item of the fields its split loads, and encode records.

`prepare` places a chart in its output size, then builds each requested field
at each stride from the stored geometry. `encode` converts the item's records
to their frames and formats. `Prepared` is a map-style dataset of items.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from typing import TYPE_CHECKING

import numpy as np
from msgspec import Struct
from msgspec.structs import replace

from ..fields import RETAINED_PATH_FIELDS
from ..sample.coordinates import Coordinates
from ..sample.records import Sample
from ..sample.types import Array, Box
from .definition import (
    FLOAT_INK_FIELDS,
    INK_FIELDS,
    PATH_FIELDS,
    RECORD_FIELDS,
    BoxOptions,
    KeypointOptions,
    Loading,
    MapOptions,
    PlotBoxOptions,
    PointOptions,
    option_of,
)
from .frames import FrameContext, encode_boxes, encode_points
from .geometry import Transform, apply_geometry, place, size_for
from .maps import (
    draw_order,
    ink_maps,
    ink_supervision,
    path_maps,
    path_supervision,
    required_option,
    scale_instances,
)
from .records import (
    BoxRecord,
    KeypointRecord,
    PointRecord,
    box_record,
    keypoint_record,
    point_record,
)
from .types import (
    ChartKey,
    EncodedField,
    _FieldSupervised,
    _FieldTarget,
    _ItemCoordinates,
    _ItemDefinition,
    _ItemImage,
    _ItemMaps,
    _ItemPlotBox,
    _ItemRecord,
    _ItemSource,
    _ItemValid,
    _SampleId,
    _SeriesPresent,
    _SourceIndex,
    _SourceSplit,
    _Transform,
)

if TYPE_CHECKING:
    from ..dataset import Dataset

_INK_MAPS = ("coverage", "visible_coverage")
_PATH_TIERS = frozenset({"points", *RETAINED_PATH_FIELDS})
_INK_NEED = (
    "the coverage and visible_coverage maps",
    "profile.masks = true, or with both maps in profile.targets",
)
_PATH_NEED = (
    "the retained series paths (instances or target_paths)",
    "profile.fields = true or profile.points = true, "
    "or with a path field such as distance in profile.targets",
)
_BOX_NEED = (
    'the chart anatomy in metadata["anatomy"]',
    "profile.anatomy = true, or with anatomy in profile.targets",
)
_SLOT_NEED = (
    'the series paths, the coverage map, or metadata["curve_provenance"]',
    "profile.points, profile.fields, or profile.masks = true, "
    "or with coverage or a path field in profile.targets",
)


class FieldMap(Struct):
    """One dense field at one stride, with the cells the loss may use."""

    target: _FieldTarget
    supervised: _FieldSupervised


class SourceRef(Struct, frozen=True):
    """Where a prepared chart came from."""

    split: _SourceSplit
    index: _SourceIndex
    sample_id: _SampleId


class Item(Struct):
    """One placed chart with the fields that its split loads, in output pixels.

    At an identity placement, `image` and the stride-1 coverage fields may
    share memory with the source chart. Copy an array before editing it in
    place.
    """

    image: _ItemImage
    valid: _ItemValid
    transform: _Transform[Transform]
    source: _ItemSource[SourceRef]
    definition: _ItemDefinition
    coordinates: _ItemCoordinates[Coordinates]
    plot_box: _ItemPlotBox
    series_present: _SeriesPresent
    maps: _ItemMaps[FieldMap]
    keypoints: _ItemRecord[KeypointRecord]
    points: _ItemRecord[PointRecord]
    boxes: _ItemRecord[BoxRecord]


def requirements(sample: Sample, fields: Collection[str]) -> None:
    """Check that a chart stores the data that each requested field comes from.

    Ink fields need the coverage and visible coverage maps. Path fields,
    keypoints, and points need the retained series paths. Boxes need the chart
    anatomy. Every split with fields loads `series_present`, which counts the
    series from the coverage map, the paths, or the curve provenance.

    Args:
        sample: Chart to load.
        fields: Requested field names.

    Raises:
        ValueError: The chart lacks the data of a field. The message names the
            field, the missing data, and the profile setting that stores it.
    """
    for name in fields:
        missing = _missing(sample, name)
        if missing is not None:
            data, setting = missing
            raise ValueError(
                f"{name} needs {data}, which this chart does not store. "
                f"Generate the charts with {setting}"
            )
    slots = _has_paths(sample) or "coverage" in sample.maps
    if fields and not (slots or _provenance(sample) is not None):
        data, setting = _SLOT_NEED
        raise ValueError(
            f"series_present needs {data}, which this chart does not store. "
            f"Generate the charts with {setting}"
        )


def _missing(sample: Sample, name: str) -> tuple[str, str] | None:
    """Return the stored data that a field needs and the chart lacks.

    Returns:
        The missing data and the setting that stores it, or None.
    """
    if name in INK_FIELDS and not all(key in sample.maps for key in _INK_MAPS):
        return _INK_NEED
    if name in (*PATH_FIELDS, "keypoints", "points") and not _has_paths(sample):
        return _PATH_NEED
    if name == "boxes" and sample.metadata.get("anatomy") is None:
        return _BOX_NEED
    return None


def _has_paths(sample: Sample) -> bool:
    """Return whether a chart retains its series paths, even if it has no series.

    A chart without series stores no instances, so the stored target names
    tell whether its profile kept the paths.

    Returns:
        True if the chart has paths or its profile stored a path target.
    """
    if sample.instances or sample.target_paths is not None:
        return True
    stored = sample.metadata.get("field_tiers")
    return isinstance(stored, dict) and not _PATH_TIERS.isdisjoint(stored)


def _provenance(sample: Sample) -> int | None:
    """Return the number of series in a chart's curve provenance.

    Every generated and archived chart stores one provenance entry per
    series, whatever its profile stores.

    Returns:
        The number of entries, or None without a provenance list.
    """
    provenance = sample.metadata.get("curve_provenance")
    return len(provenance) if isinstance(provenance, list) else None


def prepare(
    loading: Loading,
    sample: Sample,
    *,
    split: str,
    size: int | None = None,
    index: int | None = None,
    definition: str | None = None,
) -> Item:
    """Place a chart and build the fields that a split loads.

    Every field comes from the stored geometry: the paths, the coverage maps
    for ink fields, and the anatomy. No other stored map is read. The item
    keeps the definition's fingerprint, which `Collate` checks.

    Args:
        loading: Loader definition.
        sample: Chart to load.
        split: Split name. `predict` loads only the image, `valid`, and the
            placement.
        size: Index into the split's geometry sizes. None draws it by the
            chart's identity with the geometry's `choose` rule.
        index: Index of the chart in its dataset, kept in `Item.source`.
        definition: `loading.fingerprint()`, when the caller has computed it
            once for many charts. None computes it.

    Returns:
        The placed chart with each requested field at each of its strides, the
        series slots, and the records in output pixels.

    Raises:
        ValueError: The chart lacks the stored data of a requested field, a
            series path has no coverage slot, or `size` is not an index into
            the split's sizes.
    """
    fields = loading.split_fields(split)
    requirements(sample, fields)
    ink = any(name in INK_FIELDS for name in fields)
    item, placed = _placed(
        loading,
        sample,
        split=split,
        size=size,
        index=index,
        ink=ink,
        definition=loading.fingerprint() if definition is None else definition,
    )
    if not fields:
        return item
    present = _series_present(placed)
    keypoints, points, boxes = _records(
        loading, placed, item.transform, fields, len(present)
    )
    return replace(
        item,
        coordinates=placed.coordinates,
        plot_box=placed.coordinates.plot_bounds,
        series_present=present,
        maps=_dense_fields(loading, placed, item.valid, present, fields),
        keypoints=keypoints,
        points=points,
        boxes=boxes,
    )


def _placed(
    loading: Loading,
    sample: Sample,
    *,
    split: str,
    size: int | None,
    index: int | None,
    ink: bool,
    definition: str,
) -> tuple[Item, Sample]:
    """Place a chart in its output size.

    Returns:
        An item with the image, `valid`, placement, and source, and no fields,
        then the placed chart, which carries the coverage maps if `ink`.
    """
    geometry = loading.split_geometry(split)
    height, width = sample.image.shape[:2]
    sample_id = str(sample.metadata["sample_id"])
    if size is None:
        size = size_for(
            geometry, source=(width, height), sample_id=sample_id, batch_key=None
        )
    elif not 0 <= size < len(geometry.size):
        raise ValueError(
            f"size {size} is not an index into the {split} split's "
            f"geometry.size, which lists {len(geometry.size)} sizes"
        )
    transform = place((width, height), geometry.size[size], geometry)
    placed, valid = apply_geometry(
        sample, transform, geometry, maps=_INK_MAPS if ink else ()
    )
    source = SourceRef(split, index, sample_id)
    empty = np.zeros(0, dtype=bool)
    item = Item(
        placed.image,
        valid,
        transform,
        source,
        definition,
        None,
        None,
        empty,
        {},
        None,
        None,
        None,
    )
    return item, placed


def _series_present(sample: Sample) -> Array:
    """Mark the series slots whose instance exists.

    The coverage map sets the slot count when the chart stores it, then the
    largest series id of the retained paths, then the number of curve
    provenance entries. Slot `s` holds series id `s + 1`. A chart without
    retained paths has a series in every slot.

    Args:
        sample: Placed chart.

    Returns:
        A `(slots,)` bool array.

    Raises:
        ValueError: The coverage map and the curve provenance disagree on the
            number of series, or a series id exceeds the slots.
    """
    ids = [item.id for item in sample.paths_for_targets]
    coverage = sample.maps.get("coverage")
    provenance = _provenance(sample)
    if coverage is not None:
        slots = len(coverage)
        if provenance is not None and provenance != slots:
            raise ValueError(
                f"The coverage map has {slots} series slots, but "
                f'metadata["curve_provenance"] lists {provenance} series'
            )
    else:
        slots = max(ids, default=0) if ids or provenance is None else provenance
    if ids and max(ids) > slots:
        raise ValueError(
            f"A series path has id {max(ids)}, but the chart has "
            f"{slots} series slots in its coverage map"
        )
    if not _has_paths(sample):
        return np.ones(slots, dtype=bool)
    return np.isin(np.arange(1, slots + 1), ids)


def _dense_fields(
    loading: Loading,
    sample: Sample,
    valid: Array,
    present: Array,
    fields: Collection[str],
) -> dict[str, dict[int, FieldMap]]:
    """Build each requested ink and path field at each of its strides.

    Returns:
        The fields keyed by name, then stride, in request order.
    """
    names = [name for name in fields if name in INK_FIELDS or name in PATH_FIELDS]
    by_stride: dict[int, list[str]] = {}
    for name in names:
        for stride in option_of(loading.options, name, MapOptions).strides:
            by_stride.setdefault(stride, []).append(name)
    built: dict[str, dict[int, FieldMap]] = {name: {} for name in names}
    for stride, group in sorted(by_stride.items()):
        ink = [name for name in group if name in INK_FIELDS]
        path = [name for name in group if name in PATH_FIELDS]
        grid: dict[str, FieldMap] = {}
        if ink:
            grid.update(_ink_grid(loading, sample, valid, present, ink, stride))
        if path:
            grid.update(_path_grid(loading, sample, valid, present, path, stride))
        for name, field in grid.items():
            built[name][stride] = field
    return built


def _ink_grid(
    loading: Loading,
    sample: Sample,
    valid: Array,
    present: Array,
    names: list[str],
    stride: int,
) -> dict[str, FieldMap]:
    """Build ink fields on one stride's grid from the placed coverage.

    Returns:
        The fields and their supervision, keyed by name.
    """
    coverage, visible = (sample.maps[key] for key in _INK_MAPS)
    order = draw_order(sample, len(coverage))
    # Float fields ignore the threshold, so they join any threshold's group.
    by_threshold: dict[float, list[str]] = {}
    for name in names:
        threshold = option_of(loading.options, name, MapOptions).threshold
        key = (
            0.0
            if name in FLOAT_INK_FIELDS
            else required_option(threshold, name, "threshold")
        )
        by_threshold.setdefault(key, []).append(name)
    fields: dict[str, FieldMap] = {}
    for threshold, group in by_threshold.items():
        arrays = ink_maps(
            coverage, visible, group, stride=stride, threshold=threshold, order=order
        )
        for name in group:
            supervised = ink_supervision(
                name, arrays[name], valid, present, stride=stride
            )
            fields[name] = FieldMap(arrays[name], supervised)
    return fields


def _path_grid(
    loading: Loading,
    sample: Sample,
    valid: Array,
    present: Array,
    names: list[str],
    stride: int,
) -> dict[str, FieldMap]:
    """Build path fields on one stride's grid from the placed paths.

    Fields with the same radius share one projection. Offset and tangent are
    supervised where the distance at their own radius is finite.

    Returns:
        The fields and their supervision, keyed by name.
    """
    height, width = valid.shape
    shape = (math.ceil(height / stride), math.ceil(width / stride))
    paths = scale_instances(sample.paths_for_targets, stride)
    plot_box = _grid_box(sample.coordinates.plot_bounds, shape, stride)
    by_radius: dict[float | None, list[str]] = {}
    for name in names:
        radius = option_of(loading.options, name, MapOptions).radius
        by_radius.setdefault(radius, []).append(name)
    fields: dict[str, FieldMap] = {}
    for radius, group in by_radius.items():
        # A radius group also builds the distance at its radius, which offset
        # and tangent supervision need. The projection computes it anyway.
        options = dict(loading.options)
        built = group
        if radius is not None:
            distance = option_of(options, "distance", MapOptions)
            options["distance"] = replace(distance, radius=radius)
            built = [*group, "distance"]
        arrays = path_maps(
            paths, shape, built, options, plot_box=plot_box, slots=len(present)
        )
        for name in group:
            field = option_of(loading.options, name, MapOptions)
            supervised = path_supervision(
                name,
                arrays[name],
                valid,
                stride=stride,
                distance=arrays.get("distance"),
                steps=field.steps or (),
                empty=field.empty,
                present=present,
            )
            fields[name] = FieldMap(arrays[name], supervised)
    return fields


def _grid_box(plot_box: Box | None, shape: tuple[int, int], stride: int) -> Box:
    """Express the plot box in a stride grid's pixels, or cover the grid.

    Returns:
        Left, top, right, bottom in grid pixels.
    """
    if plot_box is None:
        return (0.0, 0.0, float(shape[1]), float(shape[0]))
    left, top, right, bottom = plot_box
    return (left / stride, top / stride, right / stride, bottom / stride)


def _records(
    loading: Loading,
    sample: Sample,
    transform: Transform,
    fields: Collection[str],
    slots: int,
) -> tuple[KeypointRecord | None, PointRecord | None, BoxRecord | None]:
    """Build the requested keypoint, point, and box records in output pixels.

    Point rows and keypoint series follow the `slots` series slots.

    Returns:
        Each record, or None if the split does not load it.
    """
    paths = sample.paths_for_targets
    height, width = sample.image.shape[:2]
    keypoints = (
        keypoint_record(paths, (width, height)) if "keypoints" in fields else None
    )
    points = (
        point_record(
            paths,
            sample.coordinates,
            option_of(loading.options, "points", PointOptions).count,
            slots=slots,
        )
        if "points" in fields
        else None
    )
    if "boxes" not in fields:
        return keypoints, points, None
    options = option_of(loading.options, "boxes", BoxOptions)
    boxes = box_record(
        sample.anatomy, options.classes, transform.content(), clip=options.clip
    )
    return keypoints, points, boxes


def encode(
    loading: Loading,
    item: Item,
    *,
    split: str,
    canvas: tuple[int, int] | None = None,
) -> dict[str, EncodedField]:
    """Convert an item's records to the frames and formats of a split's fields.

    Args:
        loading: Loader definition.
        item: Chart prepared for a split that loads these records.
        split: Split name.
        canvas: Padded batch width and height, needed by the `canvas` frame.

    Returns:
        The record fields that the split loads, in request order: a
        `KeypointRecord`, `PointRecord`, or `BoxRecord` with its coordinates
        in the field's frame and format, `plot_box` as an array of 4, and
        `coordinates` as the chart's output-pixel `Coordinates`. Point padding
        stays zero.

    Raises:
        ValueError: The item lacks a record or chart geometry that the split
            loads, a frame needs a canvas or plot box that is missing, or a
            normalized frame counts pixel centres on an axis of one pixel. A
            record's message starts with its field name.
    """
    names = [name for name in loading.split_fields(split) if name in RECORD_FIELDS]
    if not names:
        return {}
    if item.coordinates is None:
        raise ValueError(
            f"{names[0]} needs the chart geometry, but the item was prepared "
            "for a split that loads no fields"
        )
    context = FrameContext(item.transform, item.plot_box, item.coordinates, canvas)
    encoded: dict[str, EncodedField] = {}
    for name in names:
        try:
            encoded[name] = _encode_field(loading, item, name, context)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    return encoded


def _encode_field(
    loading: Loading, item: Item, name: str, context: FrameContext
) -> EncodedField:
    """Convert one record field to its frame and format.

    Returns:
        The converted record, plot box, or coordinates.

    Raises:
        ValueError: The item lacks the record or the plot box.
    """
    options = loading.options
    if name == "coordinates":
        return context.coordinates
    if name == "plot_box":
        if item.plot_box is None:
            raise ValueError("the chart has no plot area")
        box = np.asarray(item.plot_box, dtype=np.float64)
        return encode_boxes(box, option_of(options, name, PlotBoxOptions), context)
    record = {"keypoints": item.keypoints, "points": item.points, "boxes": item.boxes}[
        name
    ]
    if record is None:
        raise ValueError(
            f"the item has no {name}. Prepare it for a split that loads {name}"
        )
    if isinstance(record, KeypointRecord):
        key_options = option_of(options, name, KeypointOptions)
        return replace(
            record, keypoints=encode_points(record.keypoints, key_options, context)
        )
    if isinstance(record, PointRecord):
        point_options = option_of(options, name, PointOptions)
        values = encode_points(record.points, point_options, context)
        links = (
            record.links
            if point_options.links
            else np.zeros((len(record.links), 0), dtype=bool)
        )
        return replace(
            record,
            points=np.where(record.valid[..., None], values, 0.0),
            links=links,
        )
    box_options = option_of(options, name, BoxOptions)
    return replace(record, boxes=encode_boxes(record.boxes, box_options, context))


class Prepared:
    """Map-style dataset of prepared charts for one split. It pickles.

    Attributes:
        loading: Loader definition.
        dataset: Charts to prepare.
        split: Split that the charts are prepared for.
        definition: Fingerprint of `loading`, computed once.
    """

    def __init__(self, loading: Loading, dataset: Dataset[Sample], split: str) -> None:
        """Bind a definition and a dataset to a split.

        Args:
            loading: Loader definition.
            dataset: Charts to prepare.
            split: Split that the charts are prepared for.
        """
        self.loading = loading
        self.dataset = dataset
        self.split = split
        self.definition = loading.fingerprint()

    def __len__(self) -> int:
        """Return the number of charts.

        Returns:
            The dataset's length.
        """
        return len(self.dataset)

    def __getitem__(self, key: int | ChartKey) -> Item:
        """Prepare one chart.

        Args:
            key: Chart index, or a chart index and an index into the split's
                geometry sizes, as a batch sampler gives them. A size of None
                draws it by the chart's identity, as a plain index does.

        Returns:
            The prepared chart.
        """
        index, size = key if isinstance(key, tuple) else (key, None)
        return prepare(
            self.loading,
            self.dataset[index],
            split=self.split,
            size=size,
            index=index,
            definition=self.definition,
        )
