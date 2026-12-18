"""Check the loader definition, placement, coordinate frames, and items."""

import copy
import math
import pickle
import re
import warnings
import weakref
from collections.abc import Callable, Iterator, Sequence
from itertools import product
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pytest
from loading_support import (
    assert_items_equal,
    chart,
    empty_chart,
    frame_context,
    loading,
)
from msgspec.msgpack import decode as decode_msgpack
from msgspec.msgpack import encode as encode_msgpack
from msgspec.structs import replace

import synth_plot
from synth_plot import Dataset, Generator, Profile, SplitSpace, write_dataset
from synth_plot.config.loader import load_config
from synth_plot.config.types import Table
from synth_plot.fields.paths import DENSE_FIELDS, nearest_segments
from synth_plot.loading import Item, Loading, Prepared, Size, SourceRef
from synth_plot.loading.definition import (
    BOX_CLASSES,
    INK_FIELDS,
    PATH_FIELDS,
    RECORD_FIELDS,
    BoxOptions,
    CoordinateOptions,
    Geometry,
    KeypointOptions,
    MapOptions,
    PlotBoxOptions,
    PointOptions,
    option_of,
    required_option,
)
from synth_plot.loading.frames import (
    FrameContext,
    _plot_area,
    decode_boxes,
    decode_points,
    encode_boxes,
    encode_points,
)
from synth_plot.loading.geometry import (
    apply_geometry,
    aspect_group,
    choose_size,
    place,
    size_for,
)
from synth_plot.loading.maps import (
    centerline_raster,
    downsample,
    draw_order,
    ink_maps,
    ink_supervision,
    path_maps,
    path_supervision,
    scale_instances,
)
from synth_plot.loading.prepare import source_dense_fields
from synth_plot.loading.records import (
    KEYPOINT_KINDS,
    BoxRecord,
    FieldMap,
    KeypointRecord,
    PointRecord,
    box_record,
    keypoint_record,
    point_record,
)
from synth_plot.loading.types import EmptyPolicy, FrameName
from synth_plot.sample.records import Sample
from synth_plot.sample.types import Array
from synth_plot.storage.shards.records import (
    LazyMaps,
    Record,
    pack_sample,
    unpack_sample,
)
from synth_plot.storage.shards.writer import write_shards
from synth_plot.utils.types import BoxFormat
from synth_plot.views.transforms import Warp, valid_region, warp_sample


def _level(item: Item, name: str) -> FieldMap:
    """Return a dense field of an item that holds one level.

    Returns:
        The field, checked to be a single `FieldMap`.
    """
    field = item.maps[name]
    assert isinstance(field, FieldMap)
    return field


def _levels(item: Item, name: str) -> dict[int, FieldMap]:
    """Return a dense field of an item that holds a table of strides.

    Returns:
        The field, checked to be a table keyed by stride.
    """
    field = item.maps[name]
    assert isinstance(field, dict)
    return field


def test_loading_merges_defaults_files_and_settings(tmp_path: Path) -> None:
    path = tmp_path / "loading.toml"
    path.write_text(
        'fields = ["centerline", "boxes"]\n'
        "[options.centerline]\nstrides = [1, 8]\n"
        '[options.boxes]\nformat = "cxcywh"\nframe = "image"\n'
        '[splits.test]\nadd = ["coordinates"]\n'
    )
    definition = Loading.load(path, settings=["options.boxes.format=xyxy"])
    centerline = option_of(definition.options, "centerline", MapOptions)
    boxes = option_of(definition.options, "boxes", BoxOptions)
    assert centerline.strides == (1, 8)
    assert boxes.frame == "image"
    assert boxes.format == "xyxy"
    assert definition.split_fields("train") == ("centerline", "boxes")
    assert definition.split_fields("test") == ("centerline", "boxes", "coordinates")
    assert definition.split_fields("predict") == ()


def test_table_and_file_give_the_same_definition(tmp_path: Path) -> None:
    path = tmp_path / "loading.toml"
    path.write_text(
        'fields = ["distance", "points"]\n'
        '[geometry]\nmode = "letterbox"\n'
        "size = [{ width = 64, height = 64 }, { width = 96, height = 64 }]\n"
        "[options.distance]\nradius = 4.0\n"
        '[splits.validation]\nremove = ["points"]\n'
    )
    table: Table = {
        "fields": ["distance", "points"],
        "geometry": {
            "mode": "letterbox",
            "size": [{"width": 64, "height": 64}, {"width": 96, "height": 64}],
        },
        "options": {"distance": {"radius": 4.0}},
        "splits": {"validation": {"remove": ["points"]}},
    }
    from_file, from_table = Loading.load(path), Loading.load(table=table)
    assert from_file == from_table
    assert from_file.fingerprint() == from_table.fingerprint()


@pytest.mark.parametrize(
    ("table", "key"),
    [
        pytest.param(
            {"fields": ["geometric_coverage"]}, "geometric_coverage", id="unknown-field"
        ),
        pytest.param(
            {"options": {"binary": {"radius": 2.0}}},
            "options.binary.radius",
            id="radius-on-binary",
        ),
        pytest.param(
            {"options": {"soft": {"threshold": 0.3}}},
            "options.soft.threshold",
            id="threshold-on-soft",
        ),
        pytest.param({"cache": {"path": "x"}}, "cache", id="cache-table"),
        pytest.param({"preset": "x"}, "preset", id="preset-key"),
        pytest.param(
            {"presets": {"mine": {"points": {"count": 8}}}},
            "presets",
            id="presets-table",
        ),
    ],
)
def test_loading_rejects_unknown_and_irrelevant_keys(table: Table, key: str) -> None:
    with pytest.raises(ValueError, match=re.escape(key)):
        Loading.load(table=table)


def test_fingerprint_tracks_settings() -> None:
    a = loading(fields=["distance"])
    assert a.fingerprint() == loading(fields=["distance"]).fingerprint()
    assert (
        a.fingerprint()
        != loading(
            fields=["distance"], options={"distance": {"radius": 4.0}}
        ).fingerprint()
    )


def test_size_grammar_and_evaluation_sizes() -> None:
    one = loading(geometry={"size": {"width": 64, "height": 32}})
    assert one.geometry.size == (Size(64, 32),) and one.geometry.weights == (1.0,)
    many = loading(
        geometry={
            "size": {
                "choices": [{"width": 64, "height": 64}, {"width": 96, "height": 64}],
                "weights": [3, 1],
            }
        }
    )
    assert many.geometry.weights == (0.75, 0.25)
    assert many.split_geometry("validation").size == (Size(64, 64),)


def test_default_box_classes_are_the_vocabulary() -> None:
    boxes = option_of(Loading.load().options, "boxes", BoxOptions)
    assert boxes.classes == BOX_CLASSES


def test_option_of_names_the_field() -> None:
    options = Loading.load().options
    assert option_of(options, "plot_box", PlotBoxOptions).format == "xyxy"
    with pytest.raises(
        TypeError, match=r"options\.boxes is BoxOptions, not MapOptions"
    ):
        option_of(options, "boxes", MapOptions)
    with pytest.raises(KeyError, match=r"options\.coordinates is not set"):
        option_of(options, "coordinates", PointOptions)


def test_overlays_apply_in_order_and_sizes_replace_whole(tmp_path: Path) -> None:
    path = tmp_path / "loading.toml"
    path.write_text(
        'fields = ["binary"]\n[geometry]\n'
        "size = { choices = [{ width = 64, height = 64 }, { width = 96, height = 64 }] }\n"
    )
    table: Table = {
        "fields": ["soft"],
        "geometry": {"size": {"width": 32, "height": 32}},
    }
    assert Loading.load(path).geometry.weights == (0.5, 0.5)
    from_table = Loading.load(path, table=table)
    assert from_table.fields == ("soft",)
    assert from_table.geometry.size == (Size(32, 32),)
    last = Loading.load(
        path,
        table=table,
        settings=['fields=["amodal"]', "geometry.size={ width = 48, height = 48 }"],
    )
    assert last.fields == ("amodal",) and last.geometry.size == (Size(48, 48),)


def test_options_set_coordinates_over_the_defaults() -> None:
    plain = loading(
        options={
            "boxes": {"format": "cxcywh"},
            "plot_box": {"format": "cxcywh"},
            "points": {"frame": "image", "count": 16},
            "keypoints": {"frame": "image"},
        }
    )
    boxes = option_of(plain.options, "boxes", BoxOptions)
    plot_box = option_of(plain.options, "plot_box", PlotBoxOptions)
    points = option_of(plain.options, "points", PointOptions)
    keypoints = option_of(plain.options, "keypoints", KeypointOptions)
    assert (boxes.frame, boxes.format) == ("pixels", "cxcywh")
    assert (plot_box.frame, plot_box.format) == ("pixels", "cxcywh")
    assert (points.frame, points.pixel, points.count) == ("image", "edges", 16)
    assert keypoints.frame == "image"
    default = option_of(Loading.load().options, "points", PointOptions)
    assert (default.frame, default.count) == ("plot_area", 128)


def test_splits_change_fields_and_geometry() -> None:
    definition = loading(
        fields=["binary", "boxes"],
        geometry={
            "mode": "letterbox",
            "size": [{"width": 64, "height": 64}, {"width": 96, "height": 64}],
        },
        splits={
            "test": {"remove": ["boxes"], "add": ["points"]},
            "validation": {"geometry": {"mode": "resize"}},
            "calibration": {
                "geometry": {
                    "size": [{"width": 32, "height": 32}, {"width": 48, "height": 32}]
                }
            },
        },
    )
    assert definition.split_geometry("train") == definition.geometry
    test = definition.split_geometry("test")
    assert test.size == (Size(64, 64),) and test.weights == (1.0,)
    validation = definition.split_geometry("validation")
    assert validation.mode == "resize" and validation.size == (Size(64, 64),)
    calibration = definition.split_geometry("calibration")
    assert calibration.size == (Size(32, 32), Size(48, 32))
    assert calibration.mode == "letterbox"
    assert definition.split_fields("test") == ("binary", "points")
    assert definition.split_fields("validation") == ("binary", "boxes")


_ONE_SIZE = [{"width": 64, "height": 64}]


@pytest.mark.parametrize(
    ("table", "key"),
    [
        pytest.param(
            {"fields": ["distance", "distance"]}, "fields", id="field-listed-twice"
        ),
        pytest.param({"fields": "distance"}, "fields", id="fields-not-an-array"),
        pytest.param(
            {"options": {"coordinates": {"frame": "image"}}},
            "options.coordinates",
            id="coordinates-take-no-options",
        ),
        pytest.param(
            {"options": {"distance": {"radius": None}}},
            "options.distance.radius",
            id="radius-unset",
        ),
        pytest.param(
            {"options": {"distance": {"radius": 0.0}}},
            "options.distance.radius",
            id="radius-zero",
        ),
        pytest.param(
            {"options": {"centerline": {"strides": [1, 1]}}},
            "options.centerline.strides",
            id="stride-listed-twice",
        ),
        pytest.param(
            {"options": {"boxes": {"classes": ["axes", "bar"]}}},
            "options.boxes.classes",
            id="unknown-box-class",
        ),
        pytest.param(
            {"options": {"boxes": {"classes": ["axes", "axes"]}}},
            "options.boxes.classes",
            id="box-class-listed-twice",
        ),
        pytest.param(
            {"options": {"points": {"frame": "screen"}}},
            "options.points.frame",
            id="unknown-frame",
        ),
        pytest.param(
            {"splits": {"test": {"add": ["landmark"]}}},
            "splits.test.add",
            id="unknown-split-field",
        ),
        pytest.param(
            {"splits": {"test": {"add": ["soft"], "remove": ["soft"]}}},
            "splits.test",
            id="split-adds-and-removes-a-field",
        ),
        pytest.param(
            {"splits": {"test": {"cache": True}}},
            "splits.test.cache",
            id="unknown-split-key",
        ),
        pytest.param(
            {"splits": {"predict": {"add": ["soft"]}}},
            "splits.predict",
            id="predict-adds-a-field",
        ),
        pytest.param(
            {"geometry": {"weights": [1.0]}},
            "geometry.weights",
            id="weights-outside-size",
        ),
        pytest.param(
            {"geometry": {"size": {"width": 0, "height": 64}}},
            "geometry.size",
            id="zero-width",
        ),
        pytest.param(
            {"geometry": {"size": {"choices": _ONE_SIZE, "weights": [1, 2]}}},
            "geometry.size",
            id="weights-and-sizes-differ",
        ),
        pytest.param(
            {"geometry": {"size": {"choices": _ONE_SIZE, "weight": [1]}}},
            "geometry.size.weight",
            id="misspelled-weights-key",
        ),
        pytest.param(
            {"geometry": {"fill": [255, 255, 256]}},
            "geometry.fill",
            id="fill-channel-above-255",
        ),
    ],
)
def test_loading_rejects_invalid_values(table: Table, key: str) -> None:
    with pytest.raises(ValueError, match=re.escape(key)):
        Loading.load(table=table)


def test_letterbox_places_a_wide_chart() -> None:
    t = place(
        (1437, 808), Size(512, 512), loading(geometry={"mode": "letterbox"}).geometry
    )
    assert t.warp.size == (512, 512) and t.content() == (0, 112, 512, 400)
    pts = np.array([[0.0, 0.0], [1437.0, 808.0], [700.5, 3.25]])
    np.testing.assert_allclose(t.to_source(t.to_output(pts)), pts, atol=1e-9)


def test_shorter_side_caps_the_long_side() -> None:
    t = place(
        (1920, 480),
        Size(1333, 800),
        loading(geometry={"mode": "shorter_side"}).geometry,
    )
    assert t.warp.size == (1333, 333)


def test_placement_modes_scale_and_align() -> None:
    top_left = loading(geometry={"mode": "letterbox", "align": "top_left"}).geometry
    assert place((1437, 808), Size(512, 512), top_left).content() == (0, 0, 512, 288)
    resize = place(
        (384, 256), Size(512, 512), loading(geometry={"mode": "resize"}).geometry
    )
    assert resize.warp.scale == (512 / 384, 2.0)
    assert resize.content() == (0, 0, 512, 512)
    none = place((384, 256), Size(512, 512), Loading.load().geometry)
    assert none.warp == Warp((1.0, 1.0), (0.0, 0.0), (384, 256))


def test_image_normalized_cxcywh_boxes_match_a_hand_conversion() -> None:
    context = frame_context((1437, 808))
    corners = np.array([[100.0, 50.0], [300.0, 150.0]])  # source pixels
    output_box = context.transform.to_output(corners).reshape(1, 4)
    options = loading(options={"boxes": {"format": "cxcywh", "frame": "image"}})
    boxes = option_of(options.options, "boxes", BoxOptions)
    expected = [200 / 1437, 100 / 808, 200 / 1437, 100 / 808]
    np.testing.assert_allclose(
        encode_boxes(output_box, boxes, context)[0], expected, atol=1e-12
    )


@pytest.mark.parametrize(
    "edges",
    (
        (0.0, 1.0, 10.0, 1.0),
        (1.0, 0.0, 1.0, 2.0),
        (-1.0, 0.0, -1.0, 2.0),
        (1.0, 1.0, 1.0, 1.0),
        (0.0, 0.0, 10.0, -0.0),
        (0.0, math.nan, 10.0, 1.0),
    ),
    ids=("zero-height", "zero-width", "zero-width-left", "point", "zero-sign", "nan"),
)
def test_plot_area_frame_matches_the_base_on_degenerate_boxes(
    edges: tuple[float, float, float, float],
) -> None:
    left, top, right, bottom = (np.float64(edge) for edge in edges)
    box = (left, top, right, bottom)
    width, height = right - left, bottom - top  # as at a541efa
    points = np.array([[2.0, -1.0], [1.0, 1.0], [0.0, 0.0]])
    transform = place((200, 100), Size(400, 400), loading().geometry)
    context = FrameContext(transform, box, chart().coordinates, None)
    options = CoordinateOptions("plot_area", "unit", "edges")
    with np.errstate(all="ignore"):
        scale = np.array([1 / width, -1 / height])
        offset = np.array([-left / width, bottom / height])
        for got, expected in zip(_plot_area(box), (scale, offset), strict=True):
            np.testing.assert_array_equal(got, expected)
            known = ~np.isnan(expected)
            np.testing.assert_array_equal(
                np.signbit(got[known]), np.signbit(expected[known])
            )
        np.testing.assert_array_equal(
            encode_points(points, options, context), points * scale + offset
        )


def test_plot_area_frame_coefficients_keep_the_infinity_signs() -> None:
    zero, one, ten = np.float64(0.0), np.float64(1.0), np.float64(10.0)
    with np.errstate(all="ignore"):
        scale, _ = _plot_area((zero, zero, ten, -zero))
        assert scale[1] == np.inf
        scale, offset = _plot_area((-one, zero, -one, 2 * one))
        assert scale[0] == np.inf and offset[0] == np.inf


@pytest.mark.parametrize(
    "edges",
    (
        (0.0, math.inf, 10.0, math.inf),
        (0.0, -1.7e308, 10.0, 1.7e308),
    ),
    ids=("invalid", "overflow"),
)
def test_plot_area_frame_warns_once_like_the_base(
    edges: tuple[float, float, float, float],
) -> None:
    left, top, right, bottom = (np.float64(edge) for edge in edges)
    box = (left, top, right, bottom)
    points = np.array([[2.0, -1.0]])
    transform = place((200, 100), Size(400, 400), loading().geometry)
    context = FrameContext(transform, box, chart().coordinates, None)
    options = CoordinateOptions("plot_area", "unit", "edges")

    def warnings_of(work: Callable[[], object]) -> int:
        with warnings.catch_warnings(record=True) as caught, np.errstate(all="warn"):
            warnings.simplefilter("always")
            work()
        return len(caught)

    def base() -> None:  # the a541efa coefficients
        width, height = right - left, bottom - top
        np.array([1 / width, -1 / height]), np.array([-left / width, bottom / height])

    assert warnings_of(base) == 1
    assert warnings_of(lambda: encode_points(points, options, context)) == 1


def test_frames_encode_hand_computed_values() -> None:
    geometry = loading(geometry={"mode": "letterbox"}).geometry
    transform = place((200, 100), Size(400, 400), geometry)
    assert transform.content() == (0, 100, 400, 300)  # source = (output - (0, 100)) / 2
    context = FrameContext(
        transform, (100.0, 120.0, 300.0, 280.0), chart().coordinates, (500, 400)
    )
    point = np.array([[40.0, 150.0]])  # source pixel edges (20, 25)
    cases = (
        (CoordinateOptions("pixels", "unit", "edges"), (40.0, 150.0)),
        (CoordinateOptions("pixels", "unit", "centers"), (39.5, 149.5)),
        (CoordinateOptions("source_pixels", "unit", "edges"), (20.0, 25.0)),
        (CoordinateOptions("source_pixels", "unit", "centers"), (19.5, 24.5)),
        (CoordinateOptions("image", "unit", "edges"), (0.1, 0.25)),
        (CoordinateOptions("image", "unit", "centers"), (19.5 / 199, 24.5 / 99)),
        (CoordinateOptions("image", "signed", "edges"), (-0.8, -0.5)),
        (
            CoordinateOptions("image", "signed", "centers"),
            (39 / 199 - 1, 49 / 99 - 1),
        ),
        (CoordinateOptions("canvas", "unit", "edges"), (0.08, 0.375)),
        (CoordinateOptions("canvas", "unit", "centers"), (39.5 / 499, 149.5 / 399)),
        (CoordinateOptions("plot_area", "unit", "edges"), (-0.3, 0.8125)),
        (CoordinateOptions("plot_area", "signed", "edges"), (-1.6, 0.625)),
        (CoordinateOptions("centered", "unit", "edges"), (-0.8, 0.3125)),
        (CoordinateOptions("centered", "signed", "edges"), (-1.6, 0.625)),
    )
    for options, expected in cases:
        np.testing.assert_allclose(
            encode_points(point, options, context)[0],
            expected,
            atol=1e-12,
            err_msg=str(options),
        )
    lower_left = np.array([[100.0, 200.0, 200.0, 280.0]])
    plot = PlotBoxOptions("plot_area", "unit", "edges", "xyxy")
    np.testing.assert_allclose(
        encode_boxes(lower_left, plot, context)[0], (0.0, 0.0, 0.5, 0.5), atol=1e-12
    )


_FrameOption = tuple[FrameName, Literal["unit", "signed"], Literal["edges", "centers"]]


def _frame_options() -> list[_FrameOption]:
    """List every frame with the ranges and pixel conventions that it accepts.

    Returns:
        One `(frame, range, pixel)` triple for each valid combination.
    """
    options: list[_FrameOption] = []
    for frame in get_args(FrameName.__value__):
        ranges: tuple[Literal["unit", "signed"], ...] = (
            ("unit", "signed")
            if frame in ("image", "canvas", "plot_area", "centered")
            else ("unit",)
        )
        pixels: tuple[Literal["edges", "centers"], ...] = (
            ("edges", "centers")
            if frame in ("pixels", "source_pixels", "image", "canvas")
            else ("edges",)
        )
        options.extend(
            (frame, range_, pixel) for range_, pixel in product(ranges, pixels)
        )
    return options


@pytest.fixture(scope="module")
def rendered_frames() -> Iterator[FrameContext]:
    """Render the chart's frames once for the module's round trip cases.

    The context holds frozen records and tuples, so a case cannot write to it.
    The fixture still checks that its encoding is unchanged when the module ends.

    Yields:
        The letterboxed chart's frames, with a padded 512 by 512 pixel canvas.
    """
    context = frame_context((1437, 808), canvas=(512, 512))
    before = encode_msgpack(context)
    yield context
    assert encode_msgpack(context) == before, "a case changed the shared frames"


_ROUND_TRIP_POINTS = np.array([[-20.0, 3.5], [100.0, 200.0], [530.0, 600.0]])
_ROUND_TRIP_BOXES = np.array([[-20.0, 3.5, 100.0, 200.0], [90.0, 80.0, 530.0, 600.0]])


@pytest.mark.parametrize(
    ("frame", "range_", "pixel"),
    [pytest.param(*option, id="-".join(option)) for option in _frame_options()],
)
def test_points_round_trip_in_every_frame(
    frame: FrameName,
    range_: Literal["unit", "signed"],
    pixel: Literal["edges", "centers"],
    rendered_frames: FrameContext,
) -> None:
    options = CoordinateOptions(frame, range_, pixel)
    encoded = encode_points(_ROUND_TRIP_POINTS, options, rendered_frames)
    back = decode_points(encoded, options, rendered_frames)
    np.testing.assert_allclose(back, _ROUND_TRIP_POINTS, atol=1e-6)


@pytest.mark.parametrize("fmt", get_args(BoxFormat.__value__))
@pytest.mark.parametrize(
    ("frame", "range_", "pixel"),
    [
        pytest.param(*option, id="-".join(option))
        for option in _frame_options()
        if option[0] != "data"
    ],
)
def test_boxes_round_trip_in_every_frame_and_format(
    frame: FrameName,
    range_: Literal["unit", "signed"],
    pixel: Literal["edges", "centers"],
    fmt: BoxFormat,
    rendered_frames: FrameContext,
) -> None:
    options = PlotBoxOptions(frame, range_, pixel, fmt)
    encoded = encode_boxes(_ROUND_TRIP_BOXES, options, rendered_frames)
    back = decode_boxes(encoded, options, rendered_frames)
    np.testing.assert_allclose(back, _ROUND_TRIP_BOXES, atol=1e-6)


def test_plot_area_values_leave_the_unit_range_outside_the_plot(
    rendered_frames: FrameContext,
) -> None:
    plot = encode_points(
        _ROUND_TRIP_POINTS,
        CoordinateOptions("plot_area", "unit", "edges"),
        rendered_frames,
    )
    assert (plot < 0).any() and (plot > 1).any()


def test_plot_area_boxes_stay_ordered_on_reversed_axes() -> None:
    sample = chart("space.reverse_x=true", "space.reverse_y=true")
    assert sample.anatomy is not None
    context = FrameContext(
        place((384, 256), Size(384, 256), Loading.load().geometry),
        sample.coordinates.plot_bounds,
        sample.coordinates,
    )
    boxes = np.array([sample.anatomy.axes, *(t.box for t in sample.anatomy.x_ticks)])
    options = PlotBoxOptions("plot_area", "unit", "edges", "xyxy")
    encoded = encode_boxes(boxes, options, context)
    assert (encoded[:, 0] <= encoded[:, 2]).all()
    assert (encoded[:, 1] <= encoded[:, 3]).all()


def test_canvas_frame_needs_the_batch_canvas() -> None:
    options = CoordinateOptions("canvas", "unit", "edges")
    with pytest.raises(ValueError, match="canvas"):
        encode_points(np.zeros((1, 2)), options, frame_context())


def _one_pixel_wide(pixel: str) -> tuple[Loading, Item]:
    """Prepare a chart that is one pixel wide, with points on the canvas frame.

    Returns:
        The definition and the prepared item.
    """
    geometry = {
        "mode": "resize",
        "size": {"width": 1, "height": 32},
        "pad_multiple": 1,
    }
    defn = loading(
        fields=["points"],
        geometry=geometry,
        options={"points": {"frame": "canvas", "pixel": pixel}},
    )
    return defn, defn.prepare(chart(), split="train")


def test_edge_pixels_on_a_one_pixel_axis_stay_finite() -> None:
    defn, item = _one_pixel_wide("edges")
    encoded = defn.encode(item, split="train", canvas=(1, 32))["points"]
    assert isinstance(encoded, PointRecord)
    assert np.isfinite(encoded.points).all()


def test_pixel_centers_on_a_one_pixel_axis_name_the_field() -> None:
    defn, item = _one_pixel_wide("centers")
    message = r"points: the canvas frame .*centers.* needs .* width is 1"
    with pytest.raises(ValueError, match=message):
        defn.encode(item, split="train", canvas=(1, 32))


def test_frames_reject_missing_inputs_and_invalid_options() -> None:
    context = frame_context()
    centered = CoordinateOptions("centered", "unit", "edges")
    with pytest.raises(ValueError, match="plot box"):
        encode_points(np.zeros((1, 2)), centered, replace(context, plot_box=None))
    centers = CoordinateOptions("plot_area", "unit", "centers")
    with pytest.raises(ValueError, match="pixel"):
        encode_points(np.zeros((1, 2)), centers, context)
    data = PlotBoxOptions("data", "unit", "edges", "xyxy")
    with pytest.raises(ValueError, match="boxes"):
        encode_boxes(np.zeros((1, 4)), data, context)


def test_range_is_rejected_on_pixel_frames() -> None:
    with pytest.raises(ValueError, match=re.escape("options.keypoints.range")):
        loading(options={"keypoints": {"frame": "pixels", "range": "signed"}})


def test_keypoints_take_the_data_frame() -> None:
    data = loading(options={"keypoints": {"frame": "data"}})
    assert option_of(data.options, "keypoints", KeypointOptions).frame == "data"


@pytest.mark.parametrize(
    ("table", "key"),
    [
        pytest.param(
            {"options": {"keypoints": {"frame": "data", "range": "signed"}}},
            "options.keypoints.range",
            id="range-on-the-data-frame",
        ),
        pytest.param(
            {"options": {"points": {"pixel": "centers"}}},
            "options.points.pixel",
            id="centers-on-the-pixels-frame",
        ),
        pytest.param(
            {"options": {"boxes": {"frame": "data"}}},
            "options.boxes.frame",
            id="boxes-in-the-data-frame",
        ),
        pytest.param(
            {"options": {"plot_box": {"frame": "data"}}},
            "options.plot_box.frame",
            id="plot-box-in-the-data-frame",
        ),
        pytest.param(
            {"options": {"keypoints": {"frame": "centered", "pixel": "centers"}}},
            "options.keypoints.pixel",
            id="centers-on-the-centered-frame",
        ),
    ],
)
def test_coordinate_options_are_checked_at_load(table: Table, key: str) -> None:
    with pytest.raises(ValueError, match=re.escape(key)):
        Loading.load(table=table)


def test_letterbox_geometry_maps_the_sample_and_valid() -> None:
    sample = chart(size=(1437, 808))
    geometry = loading(geometry={"mode": "letterbox"}).geometry
    t = place((1437, 808), geometry.size[0], geometry)
    out, valid = apply_geometry(sample, t, geometry, maps=())
    assert out.image.shape == (512, 512, 3)
    assert not valid[:112].any() and not valid[400:].any() and valid[112:400].all()
    assert sample.anatomy is not None and out.anatomy is not None
    src = np.array(sample.anatomy.axes, float).reshape(2, 2)
    dst = np.array(out.anatomy.axes, float).reshape(2, 2)
    np.testing.assert_allclose(t.to_source(dst), src, atol=1e-6)


def test_identity_geometry_returns_the_sample() -> None:
    sample = chart()
    geometry = Loading.load().geometry
    out, valid = apply_geometry(
        sample, place((384, 256), geometry.size[0], geometry), geometry, maps=()
    )
    assert out is sample and valid.all()


def sizes_geometry(
    sizes: Sequence[tuple[int, int]],
    *,
    weights: Sequence[float] | None = None,
    choose: str = "chart",
) -> Geometry:
    choices = [{"width": w, "height": h} for w, h in sizes]
    size = {"choices": choices, "weights": weights or [1] * len(sizes)}
    return loading(geometry={"size": size, "choose": choose}).geometry


def test_size_choice_is_deterministic_and_weighted() -> None:
    g = sizes_geometry([(64, 64), (96, 64)], weights=[3, 1])
    picks = [choose_size(g, key=str(k)) for k in range(4000)]
    assert picks == [choose_size(g, key=str(k)) for k in range(4000)]
    assert abs(picks.count(0) / 4000 - 0.75) < 0.03


def test_aspect_groups_pick_the_closest_ratio() -> None:
    g = sizes_geometry([(512, 512), (640, 480), (768, 432)], choose="aspect")
    assert aspect_group(g, (1920, 1080)) == 2 and aspect_group(g, (300, 310)) == 0


def test_aspect_groups_split_tall_from_wide() -> None:
    g = sizes_geometry([(160, 96), (96, 160), (128, 128)], choose="aspect")
    assert aspect_group(g, (400, 240)) == 0
    assert aspect_group(g, (240, 400)) == 1
    assert aspect_group(g, (300, 300)) == 2


@pytest.mark.parametrize(
    "sizes",
    [
        pytest.param([(200, 100), (100, 200)], id="wide-first"),
        pytest.param([(100, 200), (200, 100)], id="tall-first"),
    ],
)
def test_aspect_ties_go_to_the_first_listed_size(sizes: list[tuple[int, int]]) -> None:
    tie = sizes_geometry(sizes, choose="aspect")
    assert aspect_group(tie, (300, 300)) == 0


def test_size_for_follows_the_choose_rule() -> None:
    sizes = [(64, 64), (96, 64), (64, 96)]
    chart_rule = sizes_geometry(sizes, choose="chart")
    batch_rule = sizes_geometry(sizes, choose="batch")
    aspect_rule = sizes_geometry(sizes, choose="aspect")
    source = (300, 200)
    for k in range(20):
        sid, batch = f"chart-{k}", f"batch-{k // 5}"
        assert size_for(
            chart_rule, source=source, sample_id=sid, batch_key=batch
        ) == choose_size(chart_rule, key=sid)
        assert size_for(
            batch_rule, source=source, sample_id=sid, batch_key=batch
        ) == choose_size(batch_rule, key=batch)
        assert size_for(
            batch_rule, source=source, sample_id=sid, batch_key=None
        ) == choose_size(batch_rule, key=sid)
        assert size_for(
            aspect_rule, source=source, sample_id=sid, batch_key=batch
        ) == aspect_group(aspect_rule, source)


def test_extreme_aspect_letterbox() -> None:
    geometry = loading(geometry={"mode": "letterbox"}).geometry
    t = place((512, 112), Size(512, 512), geometry)
    assert t.content() == (0, 200, 512, 312)
    out, valid = apply_geometry(chart(size=(512, 112)), t, geometry, maps=("coverage",))
    assert out.image.shape == (512, 512, 3)
    assert out.maps["coverage"].shape[-2:] == (512, 512)
    assert valid[200:312].all() and not valid[:200].any() and not valid[312:].any()


def test_ink_maps_match_stored_maps_at_identity() -> None:
    sample = chart()
    cov, vis = sample.maps["coverage"], sample.maps["visible_coverage"]
    order = draw_order(sample, len(cov))
    for name in INK_FIELDS:
        got = ink_maps(cov, vis, {name}, stride=1, threshold=0.0, order=order)[name]
        np.testing.assert_array_equal(got, sample.maps[name])


def test_downsample_averages_partial_blocks() -> None:
    one = np.zeros((1, 3, 3), np.float32)
    one[0, 0, 0] = 1
    np.testing.assert_allclose(
        downsample(one, 2, reduce="mean")[0], np.array([[0.25, 0], [0, 0]])
    )
    np.testing.assert_allclose(
        downsample(np.ones((1, 3, 3)), 2, reduce="mean")[0], np.ones((2, 2))
    )


def test_thin_strokes_survive_stride_8() -> None:
    sample = chart(size=(1437, 808))
    coverage = sample.maps["coverage"]
    small = ink_maps(
        coverage,
        sample.maps["visible_coverage"],
        {"amodal"},
        stride=8,
        threshold=0.0,
        order=draw_order(sample, len(coverage)),
    )
    for big, little in zip(sample.maps["amodal"], small["amodal"], strict=True):
        assert little.any() == big.any()


def test_draw_order_reads_one_based_metadata() -> None:
    sample = chart()
    assert draw_order(sample, 3) == (0, 1, 2)
    ordered = replace(sample, metadata={**sample.metadata, "draw_order": [3, 1, 2]})
    assert draw_order(ordered, 3) == (2, 0, 1)


def _overlapping(order: object) -> Sample:
    """Return a two-series chart whose series share a patch, with a stored order."""
    sample = chart()
    coverage = np.zeros((2, *sample.maps["coverage"].shape[1:]), np.float32)
    coverage[:, 10:20, 10:20] = 1
    provenance = sample.metadata["curve_provenance"]
    assert isinstance(provenance, list)
    return replace(
        sample,
        instances=sample.instances[:2],
        maps={**sample.maps, "coverage": coverage, "visible_coverage": coverage},
        metadata={
            **sample.metadata,
            "curve_provenance": provenance[:2],
            "draw_order": order,
        },
    )


def _stored_order(sample: Sample) -> tuple[int, ...] | None:
    """Write the sample as a shard record, read it back, and return its paint order."""
    record = decode_msgpack(
        encode_msgpack(pack_sample(b"spec", Profile(), sample)), type=Record
    )
    maps = unpack_sample(record, sample.image).maps
    assert isinstance(maps, LazyMaps)
    return maps.draw_order


@pytest.mark.parametrize("order", ([2, 1], [2.0, 1.0], ["2", "1"]))
def test_paint_order_reads_integral_values(order: object) -> None:
    sample = _overlapping(order)
    assert _stored_order(sample) == (1, 0)
    item = loading(fields=["instance"]).prepare(sample, split="train")
    assert _level(item, "instance").target[15, 15] == 1


@pytest.mark.parametrize("value", (True, 1.5, None))
def test_paint_order_rejects_other_values(value: object) -> None:
    with pytest.raises(ValueError, match=f"draw_order.*{re.escape(repr(value))}"):
        _stored_order(_overlapping([value]))


def test_ink_maps_threshold_drops_faint_coverage_and_keeps_floats() -> None:
    coverage = np.zeros((2, 4, 4), np.float32)
    coverage[0, 0, 0] = 0.05
    coverage[1, 2, 2] = 0.8
    maps = ink_maps(
        coverage,
        coverage,
        {"amodal", "instance", "coverage"},
        stride=2,
        threshold=0.1,
        order=(0, 1),
    )
    assert maps["amodal"].shape == (2, 2, 2)
    assert not maps["amodal"][0].any() and maps["amodal"][1, 1, 1]
    assert maps["instance"][1, 1] == 2 and maps["instance"][0, 0] == 0
    assert maps["coverage"][0, 0, 0] == pytest.approx(0.05 / 4)


def test_ink_supervision_follows_valid_and_present_slots() -> None:
    valid = np.zeros((5, 5), bool)
    valid[0, 0] = True
    present = np.array([True, False])
    flat = np.zeros((3, 3), bool)
    per_series = np.zeros((2, 3, 3), bool)
    ones = np.ones((5, 5), bool)
    assert ink_supervision("binary", flat, ones, present, stride=2).all()
    mask = ink_supervision("binary", flat, valid, present, stride=2)
    assert mask.shape == (3, 3) and mask[0, 0] and mask.sum() == 1
    mask = ink_supervision("amodal", per_series, valid, present, stride=2)
    assert mask.shape == (2, 3, 3) and mask[0, 0, 0] and mask.sum() == 1
    full = ink_supervision(
        "amodal", np.zeros((2, 5, 5), bool), valid, present, stride=1
    )
    assert full.shape == (2, 5, 5) and full[0, 0, 0] and full.sum() == 1


def test_ink_supervision_uses_the_given_stride() -> None:
    valid = np.zeros((808, 808), bool)
    valid[:, 760:] = True
    field = np.zeros((13, 13), bool)
    mask = ink_supervision("binary", field, valid, np.ones(0, bool), stride=64)
    assert mask[:, 11].all() and mask[:, 12].all() and not mask[:, :11].any()
    with pytest.raises(ValueError, match="binary at stride 32"):
        ink_supervision("binary", field, valid, np.ones(0, bool), stride=32)


def test_ink_supervision_needs_one_present_flag_per_slot() -> None:
    per_series = np.zeros((2, 3, 3), bool)
    with pytest.raises(ValueError, match="amodal has 2 series slots"):
        ink_supervision(
            "amodal", per_series, np.ones((5, 5), bool), np.ones(3, bool), stride=2
        )


def _plot_box(sample: Sample) -> tuple[float, float, float, float]:
    box = sample.coordinates.plot_bounds
    assert box is not None
    return box


def test_path_maps_match_stored_maps_at_identity() -> None:
    sample = chart()
    loading_ = Loading.load()
    names = (
        "distance",
        "offset",
        "tangent",
        "field_instance",
        "affinity",
        "centerline",
    )
    got = path_maps(
        sample.paths_for_targets,
        (256, 384),
        names,
        loading_.options,
        plot_box=_plot_box(sample),
    )
    for name in names[:-1]:
        np.testing.assert_array_equal(got[name], sample.maps[name])
    # The stored centerline is drawn from the original vertices and the redraw
    # from the densified path, so a faint Agg pixel differs. Measured: 15 of 294912.
    assert np.count_nonzero(got["centerline"] != sample.maps["centerline"]) <= 15


def test_path_maps_keep_the_dense_field_order() -> None:
    sample = chart()
    options = Loading.load().options
    # A set carries no order, so the order below comes from the fields alone.
    built = path_maps(
        sample.paths_for_targets,
        (256, 384),
        set(DENSE_FIELDS),
        options,
        plot_box=_plot_box(sample),
    )
    assert list(built) == list(DENSE_FIELDS)
    item = loading(fields=list(DENSE_FIELDS)).prepare(sample, split="train")
    assert list(item.maps) == list(DENSE_FIELDS)
    # Radius groups come in the order of their alphabetically first field, as at
    # a541efa: affinity (radius 7) before distance (radius 3).
    radii = {
        name: {"radius": 7.0 if name in ("tangent", "affinity") else 3.0}
        for name in DENSE_FIELDS
    }
    mixed = path_maps(
        sample.paths_for_targets,
        (256, 384),
        ("offset", "tangent", "distance", "affinity"),
        loading(options=radii).options,
        plot_box=_plot_box(sample),
    )
    assert list(mixed) == ["tangent", "affinity", "distance", "offset"]


def test_path_error_order_matches_the_base() -> None:
    sample = chart()
    first = sample.instances[0]
    edges = np.array([[0, len(first.path_image) + 5]], dtype=first.edges.dtype)
    broken = replace(
        sample,
        instances=[replace(first, edges=edges), *sample.instances[1:]],
        target_paths=None,
    )
    with pytest.raises(IndexError):
        loading(fields=["centerline", "offset"]).prepare(broken, split="train")
    with pytest.raises(ValueError, match="path edge"):
        loading(fields=["offset", "centerline"]).prepare(broken, split="train")


def test_distance_is_requested_only_for_offset_and_tangent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = chart()
    seen: list[set[str]] = []

    def spy(*args: Any, requested: set[str], **kwargs: Any) -> dict[str, Array]:
        seen.append(set(requested))
        return nearest_segments(*args, requested=requested, **kwargs)

    monkeypatch.setattr("synth_plot.loading.maps.nearest_segments", spy)
    path_maps(
        sample.paths_for_targets,
        (256, 384),
        ("affinity", "field_instance"),
        Loading.load().options,
        plot_box=_plot_box(sample),
    )
    loading(fields=["affinity"]).prepare(sample, split="train")
    assert seen == [{"affinity", "field_instance"}, {"affinity"}]
    seen.clear()
    loading(fields=["tangent", "affinity"]).prepare(sample, split="train")
    assert seen == [{"tangent", "affinity", "distance"}]


def test_path_distance_is_released_after_use(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = chart()
    distances: list[weakref.ReferenceType[Array]] = []
    alive: dict[str, bool] = {}

    def project(*args: Any, requested: set[str], **kwargs: Any) -> dict[str, Array]:
        if distances:
            alive["next group"] = any(ref() is not None for ref in distances)
        built = nearest_segments(*args, requested=requested, **kwargs)
        if "distance" in built:
            distances.append(weakref.ref(built["distance"]))
        return built

    def raster(*args: Any, **kwargs: Any) -> Array:
        alive["raster"] = any(ref() is not None for ref in distances)
        return centerline_raster(*args, **kwargs)

    def supervise(name: str, *args: Any, **kwargs: Any) -> Array:
        if name == "centerline":
            alive["supervision"] = any(ref() is not None for ref in distances)
        return path_supervision(name, *args, **kwargs)

    monkeypatch.setattr("synth_plot.loading.maps.nearest_segments", project)
    monkeypatch.setattr("synth_plot.loading.maps.centerline_raster", raster)
    monkeypatch.setattr("synth_plot.loading.prepare.path_supervision", supervise)
    options = {"offset": {"radius": 3.0}, "tangent": {"radius": 7.0}}
    defn = loading(fields=["offset", "centerline", "tangent"], options=options)
    defn.prepare(sample, split="train")
    assert len(distances) == 2
    assert alive == {"raster": False, "supervision": False, "next group": False}


def test_centerline_survives_stride_8() -> None:
    defn = loading(geometry={"mode": "letterbox"})
    for size in ((1437, 808), (512, 112)):
        t = place(size, defn.geometry.size[0], defn.geometry)
        out, _ = apply_geometry(chart(size=size), t, defn.geometry, maps=())
        plot_box = tuple(np.asarray(out.coordinates.plot_bounds) / 8)
        small = path_maps(
            scale_instances(out.paths_for_targets, 8),
            (64, 64),
            ("centerline",),
            defn.options,
            plot_box=plot_box,
        )["centerline"]
        for path, layer in zip(out.paths_for_targets, small, strict=True):
            assert layer.any() == bool(path.edges.any())


def test_heatmap_empty_policy() -> None:
    sample = chart()
    paths = sample.paths_for_targets
    hidden = [replace(paths[0], visible=np.zeros_like(paths[0].visible)), *paths[1:]]
    policies: tuple[tuple[EmptyPolicy, bool], ...] = (
        ("negative", True),
        ("ignore", False),
    )
    for empty, supervised in policies:
        opts = loading(options={"landmark_heatmap": {"empty": empty}}).options
        heat = path_maps(
            hidden,
            (256, 384),
            ("landmark_heatmap",),
            opts,
            plot_box=_plot_box(sample),
        )["landmark_heatmap"]
        mask = path_supervision(
            "landmark_heatmap",
            heat,
            np.ones((256, 384), bool),
            stride=1,
            distance=None,
            steps=(),
            empty=empty,
            present=np.ones(len(paths), bool),
        )
        assert not heat[0].any()
        assert mask[0].all() == supervised and mask[0].any() == supervised


def test_dense_radius_is_in_grid_pixels() -> None:
    sample = chart()
    defn = Loading.load()
    distance = path_maps(
        scale_instances(sample.paths_for_targets, 4),
        (64, 96),
        ("distance",),
        defn.options,
        plot_box=tuple(np.asarray(_plot_box(sample)) / 4),
    )["distance"]
    finite = distance[np.isfinite(distance)]
    # Radius 6 is in stride-4 grid pixels: the field reaches beyond 6 / 4 grid px.
    assert finite.size and 4.0 < finite.max() <= 6.0


def test_path_supervision_follows_distance_valid_and_steps() -> None:
    valid = np.zeros((5, 6), bool)
    valid[:, :3] = True
    distance = np.full((5, 6), np.inf, np.float32)
    distance[1, 1] = 0.5
    distance[1, 3] = 0.5
    none = np.ones(0, bool)
    mask = path_supervision(
        "distance",
        distance,
        valid,
        stride=1,
        distance=None,
        steps=(),
        empty=None,
        present=none,
    )
    assert mask.shape == (5, 6) and mask.sum() == 1 and mask[1, 1]
    vector = np.zeros((5, 6, 2), np.float32)
    mask = path_supervision(
        "offset",
        vector,
        valid,
        stride=1,
        distance=distance,
        steps=(),
        empty=None,
        present=none,
    )
    assert mask.shape == (5, 6, 2) and mask[1, 1].all() and mask.sum() == 2
    with pytest.raises(ValueError, match="tangent needs distance"):
        path_supervision(
            "tangent",
            vector,
            valid,
            stride=1,
            distance=None,
            steps=(),
            empty=None,
            present=none,
        )
    steps = ((1, 0), (0, 1), (-1, 0))
    links = np.zeros((5, 6, 3), bool)
    mask = path_supervision(
        "affinity",
        links,
        valid,
        stride=1,
        distance=None,
        steps=steps,
        empty=None,
        present=none,
    )
    assert mask[:, :2, 0].all() and not mask[:, 2:, 0].any()
    assert mask[:4, :3, 1].all() and not mask[4, :, 1].any()
    assert (
        mask[:, 1:3, 2].all() and not mask[:, 0, 2].any() and not mask[:, 3:, 2].any()
    )
    grid = path_supervision(
        "field_instance",
        np.zeros((3, 3), np.uint16),
        valid,
        stride=2,
        distance=None,
        steps=(),
        empty=None,
        present=none,
    )
    assert grid.shape == (3, 3) and grid[:, :2].all() and not grid[:, 2].any()
    with pytest.raises(ValueError, match="distance at stride 1"):
        path_supervision(
            "distance",
            np.zeros((3, 3), np.float32),
            valid,
            stride=1,
            distance=None,
            steps=(),
            empty=None,
            present=none,
        )


def test_path_supervision_limits_series_fields_to_present_slots() -> None:
    valid = np.ones((4, 4), bool)
    heat = np.zeros((2, 4, 4, 4), np.float32)
    heat[0, 2, 1, 1] = 1
    both = np.ones(2, bool)
    mask = path_supervision(
        "landmark_heatmap",
        heat,
        valid,
        stride=1,
        distance=None,
        steps=(),
        empty="ignore",
        present=both,
    )
    assert mask[0, 2].all() and mask.sum() == 16
    mask = path_supervision(
        "landmark_heatmap",
        heat,
        valid,
        stride=1,
        distance=None,
        steps=(),
        empty="negative",
        present=np.array([False, True]),
    )
    assert mask[1].all() and not mask[0].any()
    line = path_supervision(
        "centerline",
        np.zeros((2, 4, 4), bool),
        valid,
        stride=1,
        distance=None,
        steps=(),
        empty=None,
        present=np.array([True, False]),
    )
    assert line[0].all() and not line[1].any()
    with pytest.raises(ValueError, match="centerline has 2 series slots"):
        path_supervision(
            "centerline",
            np.zeros((2, 4, 4), bool),
            valid,
            stride=1,
            distance=None,
            steps=(),
            empty=None,
            present=np.ones(3, bool),
        )


def test_keypoints_need_no_landmark_raster() -> None:
    space = SplitSpace(sizes=((384, 256),), quality=())
    full = Generator(
        "keys", space=space, profile=Profile(targets=("distance", "landmark"))
    )[0]
    bare = Generator("keys", space=space, profile=Profile(targets=("distance",)))[0]
    record = keypoint_record(bare.paths_for_targets, (384, 256))
    expected = full.landmarks
    assert expected is not None
    np.testing.assert_array_equal(record.keypoints, [p.image for p in expected])
    np.testing.assert_array_equal(record.visible, [p.visible for p in expected])
    np.testing.assert_array_equal(
        record.kind, [KEYPOINT_KINDS.index(p.kind) for p in expected]
    )
    np.testing.assert_array_equal(record.series, [p.instance - 1 for p in expected])
    assert record.present.all()


def test_keypoints_outside_the_canvas_are_not_visible() -> None:
    sample = chart()
    wide = keypoint_record(sample.paths_for_targets, (384, 256))
    narrow = keypoint_record(sample.paths_for_targets, (100, 256))
    outside = wide.keypoints[:, 0] >= 100
    assert outside.any()
    assert not narrow.visible[outside].any()
    np.testing.assert_array_equal(narrow.visible[~outside], wide.visible[~outside])
    assert (narrow.present == wide.present).all()


@pytest.mark.parametrize(
    ("missing", "kept"), [((), [0, 3, 6, 9]), ((2,), [0, 4, 6, 9])]
)
def test_points_keep_exact_links_when_subsampled(
    missing: tuple[int, ...], kept: list[int]
) -> None:
    sample = chart()
    data = np.stack([np.linspace(0.0, 9.0, 10), np.zeros(10)], axis=1)
    observed = np.ones(10, bool)
    observed[list(missing)] = False
    reasons: list[str | None] = [None] * 9
    reasons[4] = "gap"  # a break between observations 4 and 5
    series = replace(
        sample.instances[0],
        observations_data=data,
        observed=observed,
        attributes={**sample.instances[0].attributes, "break_reasons": reasons},
    )
    record = point_record([series], sample.coordinates, 4)
    assert record.valid[0].tolist() == [True] * 4
    np.testing.assert_allclose(
        record.points[0], sample.coordinates.to_image(data[kept])
    )
    assert record.links[0].tolist() == [True, False, True]


def test_points_pad_short_series_as_invalid() -> None:
    sample = chart()
    record = point_record(sample.instances, sample.coordinates, 4096)
    counts = [int(path.observed.sum()) for path in sample.instances]
    assert record.valid.sum(axis=1).tolist() == counts
    assert not record.points[~record.valid].any()


def test_points_outside_axes_keep_values() -> None:
    sample = chart("space.clip_rate=1.0")
    record = point_record(sample.instances, sample.coordinates, 128)
    context = FrameContext(
        place((384, 256), Size(384, 256), Loading.load().geometry),
        sample.coordinates.plot_bounds,
        sample.coordinates,
    )
    plot = encode_points(
        record.points[record.valid],
        CoordinateOptions("plot_area", "unit", "edges"),
        context,
    )
    assert (plot < 0).any() or (plot > 1).any()


def test_boxes_follow_class_order_and_slots() -> None:
    sample = chart("space.drawing.legend_rate=1.0")
    assert sample.anatomy is not None and sample.anatomy.legend is not None
    record = box_record(
        sample.anatomy, ("legend_entry", "axes"), (0, 0, 384, 256), clip=True
    )
    entries = record.labels == 0
    assert (record.labels == 1).sum() == 1
    assert sorted(record.series[entries]) == sorted(
        e.instance - 1 for e in sample.anatomy.legend.entries
    )
    assert (record.series[~entries] == -1).all()


def test_boxes_use_the_documented_order() -> None:
    sample = chart("space.drawing.legend_rate=1.0")
    anatomy = sample.anatomy
    assert anatomy is not None and anatomy.legend is not None
    record = box_record(anatomy, BOX_CLASSES, (0, 0, 384, 256), clip=False)
    names = [BOX_CLASSES[label] for label in record.labels]
    assert names == sorted(names, key=BOX_CLASSES.index)
    assert names[0] == "axes"
    assert names.count("x_tick_label") == len(anatomy.x_ticks)
    assert names.count("legend") == 1
    assert names.count("legend_entry") == len(anatomy.legend.entries)
    assert record.boxes[0].tolist() == list(anatomy.axes)
    assert record.present.all()
    empty = box_record(None, BOX_CLASSES, (0, 0, 384, 256), clip=True)
    assert empty.boxes.shape == (0, 4) and empty.labels.shape == (0,)


def test_boxes_clip_and_mark_in_frame() -> None:
    source = chart().anatomy
    assert source is not None
    anatomy = replace(source, axes=(150.0, 10.0, 200.0, 50.0))
    record = box_record(anatomy, ("axes",), (0, 0, 100, 100), clip=True)
    assert not record.in_frame[0] and record.present[0]
    assert record.boxes[0, 2] - record.boxes[0, 0] == 0
    kept = box_record(anatomy, ("axes",), (0, 0, 100, 100), clip=False)
    assert kept.boxes[0].tolist() == [150, 10, 200, 50]
    assert not kept.in_frame[0]
    inside = box_record(
        replace(anatomy, axes=(50.0, 10.0, 200.0, 50.0)),
        ("axes",),
        (0, 0, 100, 100),
        clip=True,
    )
    assert inside.in_frame[0] and inside.boxes[0].tolist() == [50, 10, 100, 50]


def test_prepare_returns_only_requested_fields() -> None:
    item = loading(fields=["centerline", "boxes"]).prepare(chart(), split="train")
    assert set(item.maps) == {"centerline"} and item.boxes is not None
    assert item.keypoints is None and item.points is None


def test_prepare_reads_no_stored_map_but_coverage() -> None:
    sample = chart()
    defn = loading(fields=[*INK_FIELDS, *PATH_FIELDS, *RECORD_FIELDS])
    kept = {name: sample.maps[name] for name in ("coverage", "visible_coverage")}
    item = defn.prepare(sample, split="train")
    assert_items_equal(item, defn.prepare(replace(sample, maps=kept), split="train"))
    for name in ("binary", "instance", "amodal", "distance", "affinity"):
        np.testing.assert_array_equal(_level(item, name).target, sample.maps[name])


def test_predict_carries_image_valid_and_transform_only() -> None:
    sample = chart()
    defn = loading(fields=["centerline"])
    item = defn.prepare(sample, split="predict", index=3)
    assert item.maps == {} and item.boxes is None and item.points is None
    assert item.keypoints is None and item.coordinates is None
    assert item.plot_box is None and item.series_present.shape == (0,)
    assert item.image.shape == (256, 384, 3) and item.valid.all()
    assert item.source == SourceRef("predict", 3, str(sample.metadata["sample_id"]))
    assert defn.encode(item, split="predict") == {}


def test_online_and_archive_items_are_identical(tmp_path: Path) -> None:
    source = Generator(
        "parity", space=SplitSpace(sizes=((1437, 808), (384, 256)), quality=())
    )
    write_dataset(source, tmp_path / "zip", 2)
    write_shards(source, tmp_path / "tar", 2)
    defn = loading(
        geometry={"mode": "letterbox"},
        fields=[
            *("centerline", "amodal", "soft", "visible_coverage", "distance"),
            *("offset", "tangent", "affinity", "landmark_heatmap"),
            *("keypoints", "points", "boxes"),
        ],
        options={
            name: {"strides": strides}
            for name, strides in (
                ("centerline", [1, 8]),
                ("amodal", [1, 8]),
                ("soft", [1, 4]),
                ("affinity", [1, 4]),
                ("landmark_heatmap", [1, 4]),
            )
        },
    )
    for i in range(2):
        a = defn.prepare(source[i], split="train")
        amodal = _levels(a, "amodal")[8]
        blocks = downsample(a.valid, 8, reduce="any")
        assert amodal.target.shape[-2:] == (64, 64) and (~blocks).any()
        assert not amodal.valid[:, ~blocks].any()
        for root in ("zip", "tar"):
            b = defn.prepare(Dataset.offline(tmp_path / root)[i], split="train")
            assert_items_equal(a, b)


def test_source_dense_fields_distinguish_empty_from_missing() -> None:
    definition = loading(fields=["coverage"], options={"coverage": {"strides": [8]}})
    empty = empty_chart()
    fields, present = source_dense_fields(definition, empty, ("coverage",))
    assert present.shape == (0,)
    assert fields["coverage"].target.shape == (0, *empty.image.shape[:2])
    assert fields["coverage"].valid.shape == fields["coverage"].target.shape
    assert (
        source_dense_fields(definition, replace(empty, maps={}), ("coverage",))[0] == {}
    )
    prepared = definition.prepare(empty, split="train", index=0)
    native = prepared.maps["coverage"]
    assert isinstance(native, dict) and tuple(native) == (8,)
    assert prepared.definition_fingerprint == definition.fingerprint()


def test_missing_stored_data_names_the_setting() -> None:
    bare = Generator("bare", profile=Profile(targets=("binary",)))[0]
    with pytest.raises(
        ValueError, match=r"distance.*profile\.fields.*profile\.targets"
    ):
        loading(fields=["distance"]).prepare(bare, split="train")
    with pytest.raises(ValueError, match=r"boxes.*anatomy.*profile\.anatomy.*targets"):
        loading(fields=["boxes"]).prepare(bare, split="train")
    paths = Generator("bare", profile=Profile(targets=("distance",)))[0]
    with pytest.raises(ValueError, match=r"amodal.*coverage.*profile\.masks.*targets"):
        loading(fields=["amodal"]).prepare(paths, split="train")
    assert loading(fields=["distance"]).prepare(bare, split="predict").maps == {}


def test_fields_need_a_series_slot_source() -> None:
    anatomy = Generator("slots", profile=Profile(targets=("anatomy",)))[0]
    metadata = {k: v for k, v in anatomy.metadata.items() if k != "curve_provenance"}
    with pytest.raises(ValueError, match=r"series_present.*profile\.masks.*targets"):
        loading(fields=["boxes"]).prepare(
            replace(anatomy, metadata=metadata), split="train"
        )
    stored = Generator("slots", profile=Profile(targets=("anatomy", "coverage")))[0]
    item = loading(fields=["boxes"]).prepare(stored, split="train")
    slots = len(stored.maps["coverage"])
    assert slots > 0 and item.series_present.tolist() == [True] * slots
    sample = chart()
    fewer = replace(
        sample, maps={**sample.maps, "coverage": sample.maps["coverage"][:1]}
    )
    with pytest.raises(ValueError, match="coverage map has 1 series slots, but"):
        loading(fields=["boxes"]).prepare(fewer, split="train")
    metadata = {k: v for k, v in fewer.metadata.items() if k != "curve_provenance"}
    with pytest.raises(ValueError, match=r"id \d+, but the chart has 1 series slots"):
        loading(fields=["boxes"]).prepare(
            replace(fewer, metadata=metadata), split="train"
        )


def test_anatomy_only_charts_count_series_from_provenance(tmp_path: Path) -> None:
    source = Generator("slots", profile=Profile(targets=("anatomy",)))
    write_dataset(source, tmp_path / "zip", 1)
    archived = Dataset.offline(tmp_path / "zip")[0]
    provenance = source[0].metadata["curve_provenance"]
    assert isinstance(provenance, list)
    count = len(provenance)
    assert count == 4 and not source[0].maps and not source[0].instances
    for fields in (["boxes"], ["plot_box"]):
        defn = loading(fields=fields)
        for sample in (source[0], archived):
            item = defn.prepare(sample, split="train")
            assert item.series_present.tolist() == [True] * count
        assert_items_equal(
            defn.prepare(source[0], split="train"),
            defn.prepare(archived, split="train"),
        )
    metadata = {**source[0].metadata, "curve_provenance": []}
    item = loading(fields=["boxes"]).prepare(
        replace(source[0], metadata=metadata), split="train"
    )
    assert item.series_present.shape == (0,) and item.boxes is not None


def test_size_index_must_name_a_split_size() -> None:
    sizes = [{"width": 64, "height": 64}]
    defn = loading(fields=["centerline"], geometry={"mode": "letterbox", "size": sizes})
    for size in (1, -1):
        with pytest.raises(ValueError, match=r"train split's geometry\.size, which"):
            defn.prepare(chart(), split="train", size=size)


FIELDS = ["binary", "amodal", "centerline", "keypoints", "points", "boxes"]


def test_zero_and_hidden_series_prepare() -> None:
    sample, defn = chart(), loading(fields=FIELDS)
    letterbox = loading(fields=FIELDS, geometry={"mode": "letterbox"})
    item = defn.prepare(empty_chart(), split="train")
    assert item.series_present.shape == (0,)
    assert _level(item, "amodal").target.shape == (0, 256, 384)
    assert _level(item, "centerline").valid.shape == (0, 256, 384)
    assert not _level(item, "binary").target.any()
    assert item.keypoints is not None and item.points is not None
    assert item.keypoints.keypoints.shape == (0, 2) and item.points.points.shape[0] == 0
    encoded = defn.encode(item, split="train")
    assert isinstance(encoded["keypoints"], KeypointRecord)
    assert encoded["keypoints"].keypoints.shape == (0, 2)

    paths = sample.paths_for_targets
    visible = sample.maps["visible_coverage"].copy()
    visible[0] = 0
    hidden = replace(
        sample,
        target_paths=None,
        maps={**sample.maps, "visible_coverage": visible},
        instances=[
            replace(
                paths[0],
                visible=np.zeros_like(paths[0].visible),
                visibility=np.zeros_like(paths[0].visibility),
            ),
            *paths[1:],
        ],
    )
    for definition in (defn, letterbox):
        item = definition.prepare(hidden, split="train")
        assert item.keypoints is not None
        assert item.series_present[0] and _level(item, "amodal").target[0].any()
        assert not item.keypoints.visible[item.keypoints.series == 0].any()
    assert item.image.shape[:2] == (512, 512)


def test_letterboxed_records_map_back_to_source() -> None:
    defn = loading(
        geometry={"mode": "letterbox"},
        fields=["keypoints", "points", "boxes"],
        options={
            "boxes": {"format": "cxcywh", "frame": "image"},
            "keypoints": {"frame": "image"},
            "points": {"frame": "image"},
        },
    )
    box_options = option_of(defn.options, "boxes", BoxOptions)
    for size in ((384, 256), (320, 320), (512, 288), (1437, 808)):
        sample = chart(size=size)
        item = defn.prepare(sample, split="train")
        encoded = defn.encode(item, split="train")
        assert item.coordinates is not None and sample.landmarks is not None
        context = FrameContext(item.transform, item.plot_box, item.coordinates)
        keypoints = encoded["keypoints"]
        assert isinstance(keypoints, KeypointRecord)
        keys = decode_points(
            keypoints.keypoints,
            option_of(defn.options, "keypoints", KeypointOptions),
            context,
        )
        np.testing.assert_allclose(
            item.transform.to_source(keys),
            [p.image for p in sample.landmarks],
            atol=1e-6,
        )
        boxes = encoded["boxes"]
        assert isinstance(boxes, BoxRecord)
        decoded = decode_boxes(boxes.boxes, box_options, context)
        source = box_record(
            sample.anatomy, box_options.classes, (0, 0, *size), clip=False
        ).boxes
        # Clipping at a rounded content edge moves a box, so compare boxes
        # that lie inside the chart.
        inside = (
            box_record(
                sample.anatomy, box_options.classes, (0, 0, *size), clip=True
            ).boxes
            == source
        ).all(axis=1)
        assert inside.any()
        np.testing.assert_allclose(
            item.transform.to_source(decoded[inside].reshape(-1, 2)),
            source[inside].reshape(-1, 2),
            atol=1e-6,
        )
        _check_points_map_back(defn, sample, item, encoded["points"], context)


def _check_points_map_back(
    defn: Loading, sample: Sample, item: Item, points: object, context: FrameContext
) -> None:
    """Check that the kept observations decode to their source pixels."""
    assert isinstance(points, PointRecord)
    options = option_of(defn.options, "points", PointOptions)
    values = decode_points(points.points, options, context)
    expected = point_record(sample.instances, sample.coordinates, options.count)
    np.testing.assert_array_equal(points.valid, expected.valid)
    for slot in range(len(sample.instances)):
        valid = expected.valid[slot]
        assert valid.any()
        np.testing.assert_allclose(
            item.transform.to_source(values[slot, valid]),
            expected.points[slot, valid],
            atol=1e-6,
        )


def test_encode_converts_the_split_records() -> None:
    defn = loading(
        fields=["plot_box", "coordinates", "keypoints", "points"],
        options={"keypoints": {"frame": "canvas"}, "points": {"count": 4096}},
        splits={"test": {"remove": ["keypoints", "points"]}},
    )
    item = defn.prepare(chart(), split="train")
    assert item.keypoints is not None and item.plot_box is not None
    with pytest.raises(ValueError, match="canvas"):
        defn.encode(item, split="train")
    encoded = defn.encode(item, split="train", canvas=(512, 512))
    assert list(encoded) == ["plot_box", "coordinates", "keypoints", "points"]
    np.testing.assert_array_equal(encoded["plot_box"], item.plot_box)
    assert encoded["coordinates"] == item.coordinates
    keys, points = encoded["keypoints"], encoded["points"]
    assert isinstance(keys, KeypointRecord) and isinstance(points, PointRecord)
    np.testing.assert_allclose(keys.keypoints * 512, item.keypoints.keypoints)
    assert not points.valid.all() and not points.points[~points.valid].any()
    assert list(defn.encode(item, split="test")) == ["plot_box", "coordinates"]
    with pytest.raises(ValueError, match="plot_box"):
        defn.encode(replace(item, plot_box=None), split="test")
    with pytest.raises(ValueError, match="keypoints"):
        defn.encode(defn.prepare(chart(), split="test"), split="train", canvas=(1, 1))


def test_points_without_links_carry_an_empty_link_axis() -> None:
    linked = loading(fields=["points"], options={"points": {"count": 8}})
    unlinked = loading(
        fields=["points"], options={"points": {"count": 8, "links": False}}
    )
    item = linked.prepare(chart(), split="train")
    with_links = linked.encode(item, split="train")["points"]
    without = unlinked.encode(item, split="train")["points"]
    assert isinstance(with_links, PointRecord) and isinstance(without, PointRecord)
    assert item.points is not None
    assert with_links.links.shape == (len(item.points.points), 7)
    assert without.links.shape == (len(item.points.points), 0)
    assert without.links.dtype == bool
    np.testing.assert_array_equal(without.points, with_links.points)


def test_offset_is_supervised_within_its_own_radius() -> None:
    sample = chart()
    item = loading(
        fields=["distance", "offset"],
        options={"distance": {"radius": 2.0}, "offset": {"radius": 6.0}},
    ).prepare(sample, split="train")
    wide = loading(fields=["distance"]).prepare(sample, split="train")
    offset = _level(item, "offset").valid
    np.testing.assert_array_equal(offset[..., 0], _level(wide, "distance").valid)
    assert offset[..., 0].sum() > _level(item, "distance").valid.sum()


def test_prepared_dataset_pickles_and_takes_a_size() -> None:
    data = Dataset.online(
        Generator("prepared", space=SplitSpace(sizes=((192, 128),), quality=())), 3
    )
    sizes = [{"width": 64, "height": 64}, {"width": 96, "height": 64}]
    defn = loading(fields=["centerline"], geometry={"mode": "letterbox", "size": sizes})
    prepared = pickle.loads(pickle.dumps(Prepared(defn, data, "train")))
    assert len(prepared) == 3
    item = prepared[(1, 1)]
    assert item.image.shape == (64, 96, 3) and item.source.index == 1
    assert_items_equal(item, defn.prepare(data[1], split="train", size=1, index=1))
    geometry, chosen = defn.split_geometry("train"), data[2]
    height, width = chosen.image.shape[:2]
    drawn = size_for(
        geometry,
        source=(width, height),
        sample_id=str(chosen.metadata["sample_id"]),
        batch_key=None,
    )
    expected = geometry.size[drawn]
    assert prepared[2].image.shape[:2] == (expected.height, expected.width)
    assert_items_equal(
        prepared[2], defn.prepare(chosen, split="train", size=drawn, index=2)
    )


def test_online_dataset_from_config_names_its_split() -> None:
    from synth_plot.config import load_config

    data = Dataset.online(load_config(), 2, split="validation")
    assert data.split == "validation"
    assert data[0].metadata["split"] == "validation"
    assert data.identity != Dataset.online(load_config(), 2).identity


def test_online_dataset_from_config_defaults_to_train() -> None:
    from synth_plot.config import load_config

    assert Dataset.online(load_config(), 1).split == "train"


def test_split_needs_a_config() -> None:
    with pytest.raises(ValueError, match="split.*Config"):
        Dataset.online(Generator("ident"), 1, split="validation")


def test_generator_dataset_reports_split_and_identity() -> None:
    from synth_plot.utils.digest import identity_digest

    generator = Generator("ident")
    data = Dataset.online(generator, 1)
    assert data.split == "train"
    assert data.identity == identity_digest(generator.settings())


def test_archive_dataset_reports_split_and_identity(tmp_path: Path) -> None:
    from synth_plot.storage.bundles import Archive
    from synth_plot.storage.shards.reader import ShardArchive
    from synth_plot.storage.shards.writer import write_shards

    generator = Generator("ident")
    write_shards(generator, tmp_path / "tar", 1)
    write_dataset(generator, tmp_path / "zip", 1)
    shards, bundle = (Dataset.offline(tmp_path / name) for name in ("tar", "zip"))
    assert isinstance(shards.source, ShardArchive)
    assert isinstance(bundle.source, Archive)
    assert shards.split == bundle.split == "train"
    assert shards.identity == shards.source.manifest.configuration
    assert bundle.identity == bundle.source.configuration
    assert Dataset.online(generator, 1).identity not in (
        shards.identity,
        bundle.identity,
    )


def test_source_size_reads_the_untransformed_chart(tmp_path: Path) -> None:
    generator = Generator("ident")
    write_dataset(generator, tmp_path / "zip", 1)
    online = Dataset.online(generator, 1, lambda sample: sample.image[:2])
    archive = Dataset.offline(tmp_path / "zip", lambda sample: sample.image[:2])
    height, width = generator[0].image.shape[:2]
    assert online.source_size(0) == archive.source_size(0) == (width, height)


def test_root_exports_load_config_and_loading() -> None:
    assert synth_plot.Loading is Loading
    assert synth_plot.load_config is load_config


def test_definition_rejects_unmatched_weights_and_non_tables() -> None:
    geometry = loading().geometry
    values = {name: getattr(geometry, name) for name in geometry.__struct_fields__}
    message = (
        "geometry.size.weights needs one weight per size, got 1 sizes and 2 weights"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        Geometry(**(values | {"weights": (0.5, 0.5)}))
    with pytest.raises(ValueError, match="^options must be a table$"):
        loading(options=3)
    size = {"choices": [{"width": 8, "height": 8}] * 2, "weights": [math.inf, 1.0]}
    with pytest.raises(ValueError, match=r"geometry\.size\.weights must be finite"):
        loading(geometry={"size": size})


def test_overflowing_size_weights_name_the_setting() -> None:
    size = {"choices": [{"width": 8, "height": 8}] * 2, "weights": [1e308, 1e308]}
    with pytest.raises(ValueError, match=r"^geometry\.size\.weights must have"):
        loading(geometry={"size": size})
    train = {"geometry": {"size": size}}
    with pytest.raises(ValueError, match=r"^splits\.train\.geometry\.size\.weights"):
        loading(splits={"train": train})


def test_required_options_and_path_fields_name_the_problem() -> None:
    with pytest.raises(ValueError, match=r"options\.binary\.threshold is not set"):
        required_option(None, "binary", "threshold")
    assert required_option(0.5, "binary", "threshold") == 0.5
    valid, present = np.ones((4, 4), dtype=bool), np.ones(1, dtype=bool)
    for name, array in (("amodal", np.zeros((1, 4, 4))), ("binary", np.zeros((4, 4)))):
        with pytest.raises(ValueError, match=f"{name} is not a path field"):
            path_supervision(
                name,
                array,
                valid,
                stride=1,
                distance=None,
                steps=(),
                empty=None,
                present=present,
            )


def test_paths_without_coverage_count_slots_by_series_id() -> None:
    sample = chart()
    maps = {
        name: array
        for name, array in sample.maps.items()
        if name not in ("coverage", "visible_coverage")
    }
    later = replace(sample, maps=maps, instances=sample.instances[1:])
    item = loading(fields=["distance"]).prepare(later, split="train")
    assert item.series_present.tolist() == [False, True, True]


def test_chart_without_plot_area_loads_path_fields() -> None:
    sample = chart()
    bare = replace(sample, coordinates=replace(sample.coordinates, plot_bounds=None))
    item = loading(fields=["centerline"]).prepare(bare, split="train")
    line = _level(item, "centerline")
    assert item.plot_box is None and line.target.shape == (3, 256, 384)
    assert all(line.target[slot].any() for slot in range(3))


def test_encode_needs_an_item_prepared_with_fields() -> None:
    defn = loading(fields=["boxes"])
    item = defn.prepare(chart(), split="predict")
    with pytest.raises(ValueError, match="boxes needs the chart geometry"):
        defn.encode(item, split="train")


def test_points_without_break_reasons_link_every_kept_point() -> None:
    sample = chart()
    first = sample.instances[0]
    attributes = {k: v for k, v in first.attributes.items() if k != "break_reasons"}
    unbroken = replace(first, attributes=attributes)
    hidden = replace(first, id=2, observed=np.zeros_like(first.observed))
    record = point_record([unbroken, hidden], sample.coordinates, 8)
    assert record.valid[0].tolist() == [True] * 8
    assert record.links[0].tolist() == [True] * 7
    assert not record.valid[1].any() and not record.links[1].any()
    assert not record.points[1].any()


def test_dataset_rejects_a_negative_count() -> None:
    with pytest.raises(ValueError, match="nonnegative integer"):
        Dataset(Generator("count"), -1, lambda sample: sample)


def test_sparse_series_ids_keep_their_slots() -> None:
    sample = chart()
    defn = loading(fields=["points", "centerline", "landmark_heatmap", "keypoints"])
    full = defn.prepare(sample, split="train")
    sparse = defn.prepare(
        replace(sample, instances=sample.instances[1:]), split="train"
    )
    assert [item.id for item in sample.instances] == [1, 2, 3]
    assert sparse.series_present.tolist() == [False, True, True]
    assert sparse.points is not None and full.points is not None
    assert not sparse.points.valid[0].any() and not sparse.points.points[0].any()
    np.testing.assert_array_equal(sparse.points.points[1:], full.points.points[1:])
    np.testing.assert_array_equal(sparse.points.valid[1:], full.points.valid[1:])
    for name in ("centerline", "landmark_heatmap"):
        field, whole = _level(sparse, name), _level(full, name)
        assert field.target.shape == whole.target.shape and len(field.target) == 3
        assert not field.target[0].any() and not field.valid[0].any()
        np.testing.assert_array_equal(field.target[1:], whole.target[1:])
        np.testing.assert_array_equal(field.valid[1:], whole.valid[1:])
    assert sparse.keypoints is not None and full.keypoints is not None
    kept = full.keypoints.series > 0
    assert sparse.keypoints.series.tolist() == full.keypoints.series[kept].tolist()
    np.testing.assert_array_equal(
        sparse.keypoints.keypoints, full.keypoints.keypoints[kept]
    )


def test_placement_with_an_inexact_factor_keeps_whole_pixel_content() -> None:
    """Place a 1000 pixel chart at a factor of 0.512, which is not exact."""
    size = {"width": 512, "height": 512}
    for mode in ("resize", "letterbox", "shorter_side"):
        defn = loading(fields=["binary"], geometry={"mode": mode, "size": size})
        item = defn.prepare(chart(size=(1000, 600)), split="train")
        left, top, right, bottom = item.transform.content()
        assert item.valid.sum() == (right - left) * (bottom - top), mode
        assert _level(item, "binary").valid.any(), mode


def test_absent_series_slots_have_zero_ink_rows() -> None:
    sample = chart()
    ink = [*("coverage", "visible_coverage", "occluded_coverage", "amodal")]
    ink += ["multilabel", "visible_multilabel"]
    defn = loading(fields=ink)
    full = defn.prepare(sample, split="train")
    sparse = defn.prepare(
        replace(sample, instances=sample.instances[1:]), split="train"
    )
    assert sparse.series_present.tolist() == [False, True, True]
    for name in ink:
        field, whole = _level(sparse, name), _level(full, name)
        assert not field.target[0].any(), name
        assert not field.valid[0].any(), name
        np.testing.assert_array_equal(field.target[1:], whole.target[1:])
    assert whole.target[0].any() and sample.maps["coverage"][0].any()
    again = defn.prepare(sample, split="train")
    assert_items_equal(again, full)


def test_crop_then_pad_marks_only_kept_pixels_valid() -> None:
    sample = chart()
    crop = warp_sample(sample, Warp((1.0, 1.0), (0.0, 0.0), (192, 256)))
    padded = warp_sample(crop, Warp((1.0, 1.0), (0.0, 0.0), (384, 256)))
    item = loading(fields=["binary"]).prepare(padded, split="train")
    assert item.valid.shape == (256, 384)
    assert item.valid.sum() == 192 * 256 == 49_152
    assert item.valid[:, :192].all() and not item.valid[:, 192:].any()
    supervised = _level(item, "binary").valid
    assert not supervised[:, 192:].any()


def _resize_boxes_only() -> Loading:
    """Return a definition that resizes charts and loads only boxes."""
    return loading(
        fields=["boxes"],
        geometry={"mode": "resize", "size": {"width": 192, "height": 128}},
    )


def test_boxes_only_resize_checks_coverage_against_provenance() -> None:
    sample = chart()
    short = {name: sample.maps[name][:1] for name in ("coverage", "visible_coverage")}
    broken = replace(sample, maps={**sample.maps, **short})
    provenance = broken.metadata["curve_provenance"]
    assert isinstance(provenance, list) and len(provenance) == 3
    message = r"coverage map has 1 series slots.*curve_provenance.*3 series"
    for mode in ("none", "resize"):
        definition = loading(
            fields=["boxes"],
            geometry={"mode": mode, "size": {"width": 192, "height": 128}},
        )
        with pytest.raises(ValueError, match=message):
            definition.prepare(broken, split="train")


def test_boxes_only_resize_keeps_the_coverage_slots() -> None:
    sample = chart()
    stored = {
        key: value
        for key, value in sample.metadata.items()
        if key not in ("curve_provenance", "field_tiers")
    }
    bare = replace(sample, instances=[], target_paths=None, metadata=stored)
    slots = len(bare.maps["coverage"])
    assert slots == 3
    kept = loading(fields=["boxes"]).prepare(bare, split="train")
    assert kept.series_present.tolist() == [True] * slots
    resized = _resize_boxes_only().prepare(bare, split="train")
    assert resized.series_present.tolist() == kept.series_present.tolist()


def _frozen_definition() -> Loading:
    """Return a definition with fields, options, and a named split."""
    return loading(fields=["amodal"], splits={"train": {"add": ["soft"]}})


@pytest.mark.parametrize(
    ("name", "key"), (("options", "amodal"), ("splits", "train")), ids=str
)
def test_definition_mappings_reject_assignment(name: str, key: str) -> None:
    definition = _frozen_definition()
    fingerprint = definition.fingerprint()
    mapping = getattr(definition, name)
    with pytest.raises(TypeError):
        mapping[key] = mapping[key]
    assert definition.fingerprint() == fingerprint


@pytest.mark.parametrize("name", ("options", "splits"))
@pytest.mark.parametrize(
    "change",
    (
        pytest.param(lambda m, k: m.__delitem__(k), id="delete"),
        pytest.param(lambda m, k: m.update({k: m[k]}), id="update"),
        pytest.param(lambda m, k: m.pop(k), id="pop"),
        pytest.param(lambda m, k: m.popitem(), id="popitem"),
        pytest.param(lambda m, k: m.clear(), id="clear"),
        pytest.param(lambda m, k: m.setdefault("new", m[k]), id="setdefault"),
        pytest.param(lambda m, k: m.__ior__({k: m[k]}), id="merge"),
    ),
)
def test_definition_mappings_reject_every_change(
    name: str, change: Callable[[Any, str], object]
) -> None:
    definition = _frozen_definition()
    fingerprint = definition.fingerprint()
    mapping = getattr(definition, name)
    with pytest.raises(TypeError):
        change(mapping, next(iter(mapping)))
    assert definition.fingerprint() == fingerprint and len(mapping) > 0


@pytest.mark.parametrize("name", ("options", "splits"))
def test_definition_mappings_reject_initialising_again(name: str) -> None:
    definition = _frozen_definition()
    fingerprint = definition.fingerprint()
    mapping: Any = getattr(definition, name)
    keys = list(mapping)
    with pytest.raises(TypeError):
        mapping.__init__({"added": next(iter(mapping.values()))})
    assert list(mapping) == keys and definition.fingerprint() == fingerprint


def _assert_read_only(definition: Loading) -> None:
    """Check that assigning an option or a split raises a TypeError."""
    for name, key in (("options", "amodal"), ("splits", "train")):
        mapping: Any = getattr(definition, name)
        with pytest.raises(TypeError):
            mapping[key] = mapping[key]


def test_definition_pickles_with_read_only_mappings() -> None:
    definition = _frozen_definition()
    restored = pickle.loads(pickle.dumps(definition))
    assert restored == definition and restored.fingerprint() == definition.fingerprint()
    _assert_read_only(restored)
    for rebuilt in (
        copy.copy(definition),
        copy.deepcopy(definition),
        replace(definition, options=dict(definition.options)),
        Loading(
            definition.fields,
            definition.geometry,
            dict(definition.options),
            dict(definition.splits),
        ),
    ):
        assert rebuilt.fingerprint() == definition.fingerprint()
        _assert_read_only(rebuilt)


@pytest.mark.parametrize(
    ("place", "path"),
    (
        pytest.param(lambda g: {"geometry": g}, "geometry", id="shared"),
        pytest.param(
            lambda g: {"splits": {"test": {"geometry": g}}},
            "splits.test.geometry",
            id="split",
        ),
    ),
)
def test_overlay_weight_errors_name_the_setting_and_counts(
    place: Callable[[Table], Table], path: str
) -> None:
    choices = [{"width": 64, "height": 64}]
    message = (
        f"{path}.size.weights needs one weight per choice, got 1 choices and 2 weights"
    )
    size: Table = {"choices": choices, "weights": [1, 2]}
    with pytest.raises(ValueError, match=re.escape(message)):
        loading(**place({"size": size}))
    message = (
        f"{path}.size.weights must be an array with one weight per choice, "
        "got int 1 for 1 choices"
    )
    size = {"choices": choices, "weights": 1}
    with pytest.raises(ValueError, match=re.escape(message)):
        loading(**place({"size": size}))


def test_prepare_supervises_no_pixel_of_a_chart_cropped_away() -> None:
    """Load a chart whose crop left only fill, and supervise nothing of it."""
    fill = (12, 34, 56)
    sample = chart(size=(128, 96))
    cropped = warp_sample(sample, Warp((1.0, 1.0), (7.75, 0.0), (8, 96)), fill=fill)
    wide = warp_sample(cropped, Warp((16.0, 1.0), (0.0, 0.0), (128, 96)), fill=fill)
    assert (wide.image == fill).all()
    item = loading(fields=["binary"]).prepare(wide, split="train")
    assert not item.valid.any()
    assert not _level(item, "binary").valid.any()


def test_prepare_supervises_no_pixel_of_a_chart_resized_to_fill() -> None:
    """Load a 2 by 2 patch of chart that a 4 by 4 resize reduces to fill."""
    fill = (12, 34, 56)
    sample = chart()
    assert not (sample.image == fill).all(-1).any()
    crop = warp_sample(sample, Warp((1.0, 1.0), (0.0, 0.0), (2, 2)), fill=fill)
    padded = warp_sample(crop, Warp((1.0, 1.0), (47.0, 31.0), (384, 256)), fill=fill)
    size = {"width": 4, "height": 4}
    geometry = {"mode": "resize", "size": size, "fill": list(fill)}
    item = loading(fields=["binary"], geometry=geometry).prepare(padded, split="train")
    assert (item.image == fill).all()
    assert not item.valid.any()
    assert not _level(item, "binary").valid.any()


def test_prepare_drops_a_column_whose_weight_is_just_below_the_cutoff() -> None:
    """Load a chain whose first resized column holds a weight of 0.99999898."""
    shifted = warp_sample(
        chart(size=(128, 96)), Warp((1.0, 1.0), (1.0, 0.0), (128, 96))
    )
    nudged = warp_sample(
        shifted, Warp((1.0, 1.0), (2.3550785340314135e-6, 0.0), (128, 96))
    )
    cropped = warp_sample(nudged, Warp((1.0, 1.0), (-1.0, 0.0), (127, 96)))
    geometry = {"mode": "resize", "size": {"width": 64, "height": 48}}
    item = loading(fields=["binary"], geometry=geometry).prepare(cropped, split="train")
    assert not item.valid[:, 0].any()
    assert item.valid[:, 1:].all()


def _triangle_resized(values: np.ndarray, size: int) -> np.ndarray:
    """Average a row of weights with the triangle filter of a reduction.

    The filter spans the scale on each side of the output center and its
    coefficients sum to one, as in a bilinear resize.

    Returns:
        `size` weights.
    """
    scale = len(values) / size
    resized = np.empty(size)
    for index in range(size):
        centre = (index + 0.5) * scale
        low = max(int(centre - scale + 0.5), 0)
        high = min(int(centre + scale + 0.5), len(values))
        columns = np.arange(low, high)
        taps = np.clip(1 - np.abs((columns - centre + 0.5) / scale), 0, None)
        resized[index] = (taps * values[low:high]).sum() / taps.sum()
    return resized


def test_letterbox_marks_the_pixels_that_hold_the_whole_chart_weight() -> None:
    """Check the mask of a chained chart against an independent weight plane."""
    fill = (12, 34, 56)
    kept = warp_sample(
        chart(size=(192, 128)), Warp((1.0, 1.0), (0.0, 0.0), (80, 128)), fill=fill
    )
    padded = warp_sample(kept, Warp((1.0, 1.0), (20.0, 0.0), (192, 128)), fill=fill)
    columns = np.zeros(192)
    columns[20:100] = 1.0
    geometry = loading(
        geometry={
            "mode": "letterbox",
            "size": {"width": 32, "height": 30},
            "fill": list(fill),
        }
    ).geometry
    transform = place((192, 128), Size(32, 30), geometry)
    placed, mask = apply_geometry(padded, transform, geometry, maps=[])
    left, top, right, bottom = (int(edge) for edge in transform.content())
    expected = np.zeros((30, 32), dtype=bool)
    expected[top:bottom, left:right] = _triangle_resized(columns, right - left) >= (
        1 - 1e-6
    )
    assert (right - left, bottom - top) == (32, 21)
    assert expected.sum() == 21 * 12
    np.testing.assert_array_equal(mask, expected)
    assert (placed.image[mask] != fill).any(-1).all()


def test_placement_marks_the_content_rectangle_of_an_unwarped_chart() -> None:
    """Let the replayed weights alone give the placed rectangle in every mode."""
    for mode, align in product(
        ("resize", "letterbox", "shorter_side"), ("center", "top_left")
    ):
        geometry = loading(
            geometry={
                "mode": mode,
                "align": align,
                "size": {"width": 512, "height": 384},
            }
        ).geometry
        transform = place((1000, 600), Size(512, 384), geometry)
        placed, mask = apply_geometry(
            chart(size=(1000, 600)), transform, geometry, maps=[]
        )
        left, top, right, bottom = (int(edge) for edge in transform.content())
        expected = np.zeros(placed.image.shape[:2], dtype=bool)
        expected[top:bottom, left:right] = True
        np.testing.assert_array_equal(valid_region(placed), expected, err_msg=mode)
        np.testing.assert_array_equal(mask, expected, err_msg=mode)


def test_items_keep_the_fingerprint_of_their_definition() -> None:
    data = Dataset.online(
        Generator("bound", space=SplitSpace(sizes=((192, 128),), quality=())), 1
    )
    defn = loading(fields=["boxes"])
    prepared = pickle.loads(pickle.dumps(Prepared(defn, data, "train")))
    assert prepared.definition_fingerprint == defn.fingerprint()
    assert prepared[0].definition_fingerprint == defn.fingerprint()
    direct = defn.prepare(data[0], split="predict")
    assert direct.definition_fingerprint == defn.fingerprint()
    assert loading(fields=["plot_box"]).fingerprint() != defn.fingerprint()


def test_scalar_stride_gives_one_level() -> None:
    names = ("binary", "amodal", "distance", "landmark_heatmap")
    definition = loading(
        fields=list(names), options={name: {"strides": 1} for name in names}
    )
    item = definition.prepare(chart(), split="train")
    for name in names:
        assert isinstance(_level(item, name).target, np.ndarray)
    assert _level(item, "binary").target.shape == (256, 384)
    assert _level(item, "binary").valid.shape == (256, 384)
    assert _level(item, "amodal").target.shape[-2:] == (256, 384)
    assert _level(item, "distance").target.shape == (256, 384)
    assert _level(item, "landmark_heatmap").target.shape[-2:] == (256, 384)
    coarse = loading(fields=["binary"], options={"binary": {"strides": 4}})
    assert _level(coarse.prepare(chart(), split="train"), "binary").target.shape == (
        64,
        96,
    )


def test_array_strides_give_a_stride_table() -> None:
    sample = chart()
    for strides in ([1, 8], [4], [8, 1]):
        definition = loading(
            fields=["binary", "distance"],
            options={name: {"strides": strides} for name in ("binary", "distance")},
        )
        item = definition.prepare(sample, split="train")
        for name in ("binary", "distance"):
            table = _levels(item, name)
            assert list(table) == strides
            for stride, field in table.items():
                grid = (-(-256 // stride), -(-384 // stride))
                assert field.target.shape == grid
                assert field.valid.shape == grid


@pytest.mark.parametrize("name", ("binary", "distance", "landmark_heatmap"))
@pytest.mark.parametrize(
    "strides",
    (0, -1, [], [1, 1], [1, 0], 1.5, [1, 2.5], "8", True, [True], None),
    ids=repr,
)
def test_strides_reject_invalid_values(name: str, strides: object) -> None:
    with pytest.raises(ValueError, match=re.escape(f"options.{name}.strides")):
        loading(options={name: {"strides": strides}})


def test_packaged_defaults_are_single_scale() -> None:
    definition = loading()
    dense = (*INK_FIELDS, *PATH_FIELDS)
    for name in dense:
        assert option_of(definition.options, name, MapOptions).strides == 1, name
    item = loading(fields=list(dense)).prepare(chart(), split="train")
    assert all(isinstance(field, FieldMap) for field in item.maps.values())
