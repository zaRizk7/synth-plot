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
from msgspec.structs import replace

from ..fields import RETAINED_PATH_FIELDS
from ..sample.records import Sample
from ..sample.types import Array, Box
from .definition import (
    FLOAT_INK_FIELDS,
    INK_FIELDS,
    PATH_FIELDS,
    RECORD_FIELDS,
    SERIES_MAPS,
    BoxOptions,
    KeypointOptions,
    Loading,
    MapOptions,
    PlotBoxOptions,
    PointOptions,
    option_of,
    required_option,
)
from .frames import FrameContext, encode_boxes, encode_points
from .geometry import Transform, apply_geometry, place, size_for
from .maps import (
    draw_order,
    ink_maps,
    ink_supervision,
    path_fields,
    path_supervision,
    scale_instances,
)
from .records import (
    BoxRecord,
    FieldMap,
    Item,
    KeypointRecord,
    PointRecord,
    SourceRef,
    box_record,
    keypoint_record,
    point_record,
)
from .types import ChartKey, EncodedField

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
    slots = has_paths(sample) or "coverage" in sample.maps
    if fields and not (slots or _provenance(sample) is not None):
        data, setting = _SLOT_NEED
        raise ValueError(
            f"series_present needs {data}, which this chart does not store. "
            f"Generate the charts with {setting}"
        )


def _missing(sample: Sample, name: str) -> tuple[str, str] | None:
    """Return the stored data that a field needs and the chart lacks.

    Args:
        sample: Chart to load.
        name: Name of one requested field.

    Returns:
        The missing data and the setting that stores it, or None.
    """
    if name in INK_FIELDS and not all(key in sample.maps for key in _INK_MAPS):
        return _INK_NEED
    if name in (*PATH_FIELDS, "keypoints", "points") and not has_paths(sample):
        return _PATH_NEED
    if name == "boxes" and sample.metadata.get("anatomy") is None:
        return _BOX_NEED
    return None


def has_paths(sample: Sample) -> bool:
    """Return whether a chart retains its series paths, even if it has no series.

    A chart without series stores no instances, so the stored target names
    tell whether its profile kept the paths.

    Args:
        sample: Chart to load, before placement.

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

    Args:
        sample: Chart to load, before placement.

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
    definition_fingerprint: str | None = None,
) -> Item:
    """Place a chart and build the fields that a split loads.

    Every field comes from the stored geometry: the paths, the coverage maps
    for ink fields and the series slots, and the anatomy. No other stored map
    is read. The item keeps the definition's fingerprint, which `Collate`
    checks.

    Args:
        loading: Loader definition.
        sample: Chart to load.
        split: Split name. `predict` loads only the image, `valid`, and the
            placement.
        size: Index into the split's geometry sizes. None draws it by the
            chart's identity with the geometry's `choose` rule.
        index: Index of the chart in its dataset, kept in `Item.source`.
        definition_fingerprint: `loading.fingerprint()`, when the caller has
            computed it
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
    present = _series_present(sample) if fields else None
    ink = any(name in INK_FIELDS for name in fields)
    item, placed = _placed(
        loading,
        sample,
        split=split,
        size_index=size,
        index=index,
        ink=ink,
        definition_fingerprint=(
            loading.fingerprint()
            if definition_fingerprint is None
            else definition_fingerprint
        ),
    )
    if present is None:
        return item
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
    size_index: int | None,
    index: int | None,
    ink: bool,
    definition_fingerprint: str,
) -> tuple[Item, Sample]:
    """Place a chart in its output size.

    Args:
        loading: Loader definition.
        sample: Source chart, before placement.
        split: Split name, which selects the geometry.
        size_index: Index into the split's `geometry.size`, which lists the
            output sizes as width and height. None picks it by the split's
            `choose` rule from the source chart's width, height, and identity.
        index: Index of the chart in its dataset, kept in `SourceRef`.
        ink: Whether the placed chart must carry the coverage maps that the
            ink fields read. `prepare` counts the series slots on the source
            chart before this placement.
        definition_fingerprint: `loading.fingerprint()`, kept in the item.

    Returns:
        An item with the image, `valid`, placement, and source, and no fields,
        then the placed chart, which carries the coverage maps if `ink`.
    """
    geometry = loading.split_geometry(split)
    height, width = sample.image.shape[:2]
    sample_id = str(sample.metadata["sample_id"])
    if size_index is None:
        size_index = size_for(
            geometry, source=(width, height), sample_id=sample_id, batch_key=None
        )
    elif not 0 <= size_index < len(geometry.size):
        raise ValueError(
            f"size {size_index} is not an index into the {split} split's "
            f"geometry.size, which lists {len(geometry.size)} sizes"
        )
    transform = place((width, height), geometry.size[size_index], geometry)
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
        definition_fingerprint,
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
    retained paths has a series in every slot. Count them on the source
    chart, because a placement keeps only the maps that its fields need.

    Args:
        sample: Source chart, before placement.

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
    if not has_paths(sample):
        return np.ones(slots, dtype=bool)
    return np.isin(np.arange(1, slots + 1), ids)


def source_dense_fields(
    loading: Loading, sample: Sample, names: Collection[str]
) -> tuple[dict[str, FieldMap], Array]:
    """Build dense truth on the source chart's stride-one grid.

    Args:
        loading: Loader definition, which gives each field's options.
        sample: Source chart, before placement.
        names: Ink and path field names. A field whose stored data the chart
            lacks is left out.

    Returns:
        The fields in name order, with every source pixel eligible for their
        supervision, and one flag per series slot. A chart without series can
        supply a field.

    Raises:
        TypeError: A name with stored data is not an ink or path field.
    """
    available = sorted(name for name in names if _missing(sample, name) is None)
    for name in available:
        option_of(loading.options, name, MapOptions)
    present = _series_present(sample)
    valid = np.ones(sample.image.shape[:2], dtype=bool)
    fields = _dense_grid(loading, sample, valid, present, available, 1)
    return {name: fields[name] for name in available}, present


def _dense_fields(
    loading: Loading,
    sample: Sample,
    valid: Array,
    present: Array,
    fields: Collection[str],
) -> dict[str, FieldMap | dict[int, FieldMap]]:
    """Build each requested ink and path field at each of its strides.

    Args:
        loading: Loader definition, which gives each field's strides and
            options.
        sample: Placed chart, which holds the coverage maps and paths in
            output pixels.
        valid: `(height, width)` mask of the full-resolution output pixels
            that show the chart. Each stride's supervision reduces it to the
            stride's grid.
        present: Bool array with one entry per series slot, true where the
            slot's instance exists.
        fields: Names of the fields that the split loads. Records are skipped.

    Returns:
        The fields in request order. A field with an integer `strides` is one
        `FieldMap`, and a field with an array is a table keyed by stride in
        the array's order.
    """
    names = [name for name in fields if name in INK_FIELDS or name in PATH_FIELDS]
    options = {name: option_of(loading.options, name, MapOptions) for name in names}
    by_stride: dict[int, list[str]] = {}
    for name in names:
        for stride in options[name].levels:
            by_stride.setdefault(stride, []).append(name)
    built = {
        stride: _dense_grid(loading, sample, valid, present, group, stride)
        for stride, group in sorted(by_stride.items())
    }
    return {
        name: {stride: built[stride][name] for stride in option.strides}
        if isinstance(option.strides, tuple)
        else built[option.strides][name]
        for name, option in options.items()
    }


def _dense_grid(
    loading: Loading,
    sample: Sample,
    valid: Array,
    present: Array,
    names: list[str],
    stride: int,
) -> dict[str, FieldMap]:
    """Build the ink and path fields of one stride's grid.

    Args:
        loading: Loader definition, which gives each field's options.
        sample: Chart with the coverage maps and paths of its ink and path
            fields.
        valid: `(height, width)` full-resolution mask of the pixels that show
            the chart.
        present: Bool array with one entry per series slot.
        names: Fields to build. Other names are skipped.
        stride: Output stride of the grid, in image pixels per cell.

    Returns:
        The fields and their supervision, keyed by name.
    """
    ink = [name for name in names if name in INK_FIELDS]
    path = [name for name in names if name in PATH_FIELDS]
    fields = _ink_grid(loading, sample, valid, present, ink, stride) if ink else {}
    if path:
        fields |= _path_grid(loading, sample, valid, present, path, stride)
    return fields


def _ink_grid(
    loading: Loading,
    sample: Sample,
    valid: Array,
    present: Array,
    names: list[str],
    stride: int,
) -> dict[str, FieldMap]:
    """Build ink fields on one stride's grid from the placed coverage.

    Args:
        loading: Loader definition, which gives each field's options.
        sample: Placed chart with the `coverage` and `visible_coverage` maps.
        valid: `(height, width)` full-resolution mask of the pixels that show
            the chart.
        present: Bool array with one entry per series slot.
        names: Ink fields to build at this stride.
        stride: Output stride of the grid, in image pixels per cell.

    Returns:
        The fields and their supervision, keyed by name. A per-series field is
        zero in the slots without a series.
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
            target = arrays[name]
            supervised = ink_supervision(name, target, valid, present, stride=stride)
            if name in SERIES_MAPS and not present.all():
                # The copy keeps the source chart's coverage, which an identity
                # placement shares, and the absent slot holds no series.
                target = target.copy()
                target[~present] = 0
            fields[name] = FieldMap(target, supervised)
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

    Args:
        loading: Loader definition, which gives each field's options.
        sample: Placed chart with its series paths and plot bounds, in output
            pixels. The paths are divided by the stride before projection.
        valid: `(height, width)` full-resolution mask of the pixels that show
            the chart. It sets the grid shape, `ceil(height / stride)` by
            `ceil(width / stride)`.
        present: Bool array with one entry per series slot, so `len(present)`
            is the series-slot count.
        names: Path fields to build at this stride.
        stride: Output stride of the grid, in image pixels per cell.

    Returns:
        The fields and their supervision, keyed by name.
    """
    height, width = valid.shape
    shape = (math.ceil(height / stride), math.ceil(width / stride))
    paths = scale_instances(sample.paths_for_targets, stride)
    plot_box = _grid_box(sample.coordinates.plot_bounds, shape, stride)
    fields: dict[str, FieldMap] = {}
    for name, array, distance in path_fields(
        paths,
        shape,
        names,
        loading.options,
        plot_box=plot_box,
        slots=len(present),
        distances=True,
    ):
        options = option_of(loading.options, name, MapOptions)
        supervised = path_supervision(
            name,
            array,
            valid,
            stride=stride,
            distance=distance,
            steps=options.steps or (),
            empty=options.empty,
            present=present,
        )
        fields[name] = FieldMap(array, supervised)
        del distance  # the next group's build must not find it alive
    return fields


def _grid_box(plot_box: Box | None, shape: tuple[int, int], stride: int) -> Box:
    """Express the plot box in a stride grid's pixels, or cover the grid.

    Args:
        plot_box: Left, top, right, bottom of the plot area in output pixels,
            or None for a chart without one.
        shape: Grid height and width in cells.
        stride: Output stride, which divides the plot box into grid pixels.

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

    Args:
        loading: Loader definition, which gives the record options.
        sample: Placed chart, with paths, coordinates, and anatomy in output
            pixels.
        transform: Placement of the chart, whose `content()` clips the boxes.
        fields: Names of the fields that the split loads.
        slots: Number of series slots, which is `len(series_present)`. Row `s`
            of `points` holds series ID `s + 1`.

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
            normalized frame counts pixel centers on an axis of one pixel. A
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

    Args:
        loading: Loader definition, which gives the field's options.
        item: Prepared chart, with its records in output pixels.
        name: Record field name: `keypoints`, `points`, `boxes`, `plot_box`,
            or `coordinates`.
        context: Placement and geometry that the frames refer to.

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
        definition_fingerprint: Fingerprint of `loading`, computed once.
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
        self.definition_fingerprint = loading.fingerprint()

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
        index, size_index = key if isinstance(key, tuple) else (key, None)
        return prepare(
            self.loading,
            self.dataset[index],
            split=self.split,
            size=size_index,
            index=index,
            definition_fingerprint=self.definition_fingerprint,
        )
