"""Hold prepared charts, and build keypoint, point, and box records in output pixels.

`Item` is one prepared chart, with its `SourceRef` and its dense fields as
`FieldMap` values. Use `keypoint_record`, `point_record`, and `box_record` on a
placed chart. Convert the results to a record field's frame with
`loading.frames`.
"""

import numpy as np
from msgspec import Struct, convert

from ..fields.landmarks import landmark_records
from ..sample.coordinates import Coordinates
from ..sample.localization import Anatomy, Landmark
from ..sample.records import Instance
from ..sample.types import Box
from . import types as field_types
from .geometry import Transform

KEYPOINT_KINDS = ("start", "end", "minimum", "maximum")
_TEXT_ROLES = ("title", "x_label", "y_label", "annotation")


class KeypointRecord(Struct):
    """Endpoints and extrema of the series, in output pixels."""

    keypoints: field_types._Keypoints
    present: field_types._KeypointPresent
    visible: field_types._KeypointVisible
    series: field_types._KeypointSeries
    kind: field_types._KeypointKind


class PointRecord(Struct):
    """Observed curve points per series slot, with exact links between them."""

    points: field_types._CurvePoints
    valid: field_types._CurveValid
    links: field_types._CurveLinks


class BoxRecord(Struct):
    """Labelled chart element boxes in output pixels."""

    boxes: field_types._Boxes
    labels: field_types._BoxLabels
    present: field_types._BoxPresent
    in_frame: field_types._BoxInFrame
    series: field_types._BoxSeries


class FieldMap(Struct):
    """One dense field at one stride, with the cells the loss may use."""

    target: field_types._FieldTarget
    supervised: field_types._FieldSupervised


class SourceRef(Struct, frozen=True):
    """Where a prepared chart came from."""

    split: field_types._SourceSplit
    index: field_types._SourceIndex
    sample_id: field_types._SampleId


class Item(Struct):
    """One placed chart with the fields that its split loads, in output pixels.

    At an identity placement, `image` and the stride-1 coverage fields may
    share memory with the source chart. Copy an array before editing it in
    place.
    """

    image: field_types._ItemImage
    valid: field_types._ItemValid
    transform: field_types._Transform[Transform]
    source: field_types._ItemSource[SourceRef]
    definition_fingerprint: field_types._DefinitionFingerprint
    coordinates: field_types._ItemCoordinates[Coordinates]
    plot_box: field_types._ItemPlotBox
    series_present: field_types._SeriesPresent
    maps: field_types._ItemMaps[FieldMap]
    keypoints: field_types._ItemRecord[KeypointRecord]
    points: field_types._ItemRecord[PointRecord]
    boxes: field_types._ItemRecord[BoxRecord]


def keypoint_record(
    instances: list[Instance], canvas: tuple[int, int]
) -> KeypointRecord:
    """Place the endpoints and extrema of each series path.

    Args:
        instances: Series paths in output pixels.
        canvas: Canvas width and height in pixels.

    Returns:
        One keypoint per kind and series with a path. A keypoint outside the
        canvas is not visible.
    """
    width, height = canvas
    landmarks = convert(landmark_records(instances), list[Landmark])
    keypoints = np.array([item.image for item in landmarks], dtype=np.float64)
    keypoints = keypoints.reshape(-1, 2)
    inside = (
        (keypoints[:, 0] >= 0)
        & (keypoints[:, 0] < width)
        & (keypoints[:, 1] >= 0)
        & (keypoints[:, 1] < height)
    )
    return KeypointRecord(
        keypoints=keypoints,
        present=np.ones(len(landmarks), dtype=bool),
        visible=np.array([item.visible for item in landmarks], dtype=bool) & inside,
        series=np.array([item.instance - 1 for item in landmarks], dtype=np.int64),
        kind=np.array(
            [KEYPOINT_KINDS.index(item.kind) for item in landmarks], dtype=np.int64
        ),
    )


def point_record(
    instances: list[Instance],
    coordinates: Coordinates,
    count: int,
    *,
    slots: int | None = None,
) -> PointRecord:
    """Map the observed points of each series to output pixels.

    A series with more than `count` observed points keeps evenly spaced ones.
    A link joins two kept points only when every interval between them was
    drawn. Row `s` holds series id `s + 1`.

    Args:
        instances: Series with one-based ids.
        coordinates: Mapping from data units to output pixels.
        count: Number of point slots per series.
        slots: Number of series rows, at least the largest series id. None
            uses the largest series id.

    Returns:
        Points, validity, and links, with shorter series padded as invalid and
        a missing series as an invalid row.
    """
    series = max((item.id for item in instances), default=0) if slots is None else slots
    points = np.zeros((series, count, 2), dtype=np.float64)
    valid = np.zeros((series, count), dtype=bool)
    links = np.zeros((series, count - 1), dtype=bool)
    for item in instances:
        slot = item.id - 1
        keep = np.flatnonzero(item.observed)
        reasons = item.attributes.get("break_reasons")
        if not isinstance(reasons, list) or not reasons:
            reasons = [None] * (len(item.observed) - 1)
        broken = np.cumsum([False, *(reason is not None for reason in reasons)])
        if len(keep) > count:
            keep = keep[
                np.unique(np.round(np.linspace(0, len(keep) - 1, count)).astype(int))
            ]
        if not len(keep):
            continue
        points[slot, : len(keep)] = coordinates.to_image(item.observations_data[keep])
        valid[slot, : len(keep)] = True
        links[slot, : len(keep) - 1] = broken[keep[1:]] == broken[keep[:-1]]
    return PointRecord(points=points, valid=valid, links=links)


def box_record(
    anatomy: Anatomy | None, classes: tuple[str, ...], content: Box, *, clip: bool
) -> BoxRecord:
    """List the chart element boxes of the requested classes.

    Boxes come in this order: axes, title, x label, y label, annotation, x tick
    labels, y tick labels, legend, then legend entries.

    Args:
        anatomy: Drawn chart geometry in output pixels, or None.
        classes: Box classes to keep. A label is a class's index in this tuple.
        content: Placed chart as left, top, right, bottom in output pixels.
        clip: Clip the boxes to `content`.

    Returns:
        The boxes, their labels, and whether each has area inside `content`.
    """
    named: list[tuple[str, Box, int]] = []
    if anatomy is not None:
        named.append(("axes", anatomy.axes, -1))
        named.extend(
            (role, anatomy.text[role].box, -1)
            for role in _TEXT_ROLES
            if role in anatomy.text
        )
        named.extend(("x_tick_label", tick.box, -1) for tick in anatomy.x_ticks)
        named.extend(("y_tick_label", tick.box, -1) for tick in anatomy.y_ticks)
        if anatomy.legend is not None:
            named.append(("legend", anatomy.legend.box, -1))
            named.extend(
                ("legend_entry", entry.box, entry.instance - 1)
                for entry in anatomy.legend.entries
            )
    kept = [item for item in named if item[0] in classes]
    boxes = np.array([box for _, box, _ in kept], dtype=np.float64).reshape(-1, 4)
    low = np.array(content[:2] * 2, dtype=np.float64)
    high = np.array(content[2:] * 2, dtype=np.float64)
    clipped = np.minimum(np.maximum(boxes, low), high)
    in_frame = (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
    return BoxRecord(
        boxes=clipped if clip else boxes,
        labels=np.array([classes.index(name) for name, _, _ in kept], dtype=np.int64),
        present=np.ones(len(kept), dtype=bool),
        in_frame=in_frame,
        series=np.array([series for _, _, series in kept], dtype=np.int64),
    )
