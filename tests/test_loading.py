"""Check the loader definition, placement, coordinate frames, and items."""

import copy
import math
import pickle
import re
import warnings
from collections.abc import Callable, Iterator, Sequence
from itertools import product
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pytest
from loading_support import chart, frame_context, loading
from msgspec.msgpack import decode as decode_msgpack
from msgspec.msgpack import encode as encode_msgpack
from msgspec.structs import replace

from synth_plot import Dataset, Generator, Profile, write_dataset
from synth_plot.config.types import Table
from synth_plot.loading import Loading, Size
from synth_plot.loading.definition import (
    BOX_CLASSES,
    INK_FIELDS,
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
    downsample,
    draw_order,
    ink_maps,
    ink_supervision,
    path_maps,
    path_supervision,
    scale_instances,
)
from synth_plot.loading.types import BoxFormat, EmptyPolicy, FrameName
from synth_plot.sample.records import Sample
from synth_plot.storage.shards.records import (
    LazyMaps,
    Record,
    pack_sample,
    unpack_sample,
)
from synth_plot.views.transforms import Warp, valid_region, warp_sample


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


def test_dataset_rejects_a_negative_count() -> None:
    with pytest.raises(ValueError, match="nonnegative integer"):
        Dataset(Generator("count"), -1, lambda sample: sample)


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


@pytest.mark.parametrize("name", ("binary", "distance", "landmark_heatmap"))
@pytest.mark.parametrize(
    "strides",
    (0, -1, [], [1, 1], [1, 0], 1.5, [1, 2.5], "8", True, [True], None),
    ids=repr,
)
def test_strides_reject_invalid_values(name: str, strides: object) -> None:
    with pytest.raises(ValueError, match=re.escape(f"options.{name}.strides")):
        loading(options={name: {"strides": strides}})
