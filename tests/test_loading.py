"""Check the loader definition, placement, and coordinate frames."""

from itertools import product
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pytest
from loading_support import chart, frame_context, loading
from msgspec.structs import replace

from synth_plot.config.types import Table
from synth_plot.loading import Loading, Size
from synth_plot.loading.definition import (
    BOX_CLASSES,
    BoxOptions,
    CoordinateOptions,
    KeypointOptions,
    MapOptions,
    PlotBoxOptions,
    PointOptions,
    option_of,
)
from synth_plot.loading.frames import (
    FrameContext,
    decode_boxes,
    decode_points,
    encode_boxes,
    encode_points,
)
from synth_plot.loading.geometry import place
from synth_plot.loading.types import BoxFormat, FrameName
from synth_plot.views.transforms import Warp


def test_loading_merges_defaults_preset_files_and_settings(tmp_path: Path) -> None:
    path = tmp_path / "loading.toml"
    path.write_text(
        'preset = "detr"\nfields = ["centerline", "boxes"]\n'
        "[options.centerline]\nstrides = [1, 8]\n"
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
        'preset = "unet"\nfields = ["distance", "points"]\n'
        '[geometry]\nmode = "letterbox"\n'
        "size = [{ width = 64, height = 64 }, { width = 96, height = 64 }]\n"
        "[options.distance]\nradius = 4.0\n"
        '[splits.validation]\nremove = ["points"]\n'
    )
    table: Table = {
        "preset": "unet",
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


def test_loading_rejects_unknown_and_irrelevant_keys() -> None:
    cases: tuple[tuple[Table, str], ...] = (
        ({"fields": ["geometric_coverage"]}, "geometric_coverage"),
        ({"options": {"binary": {"radius": 2.0}}}, "options.binary.radius"),
        ({"cache": {"path": "x"}}, "cache"),
    )
    for table, key in cases:
        with pytest.raises(ValueError, match=key):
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


def test_presets_set_coordinate_options_under_user_options() -> None:
    plain = loading(preset="plain_detr")
    boxes = option_of(plain.options, "boxes", BoxOptions)
    plot_box = option_of(plain.options, "plot_box", PlotBoxOptions)
    assert (boxes.frame, boxes.format) == ("pixels", "cxcywh")
    assert (plot_box.frame, plot_box.format) == ("pixels", "cxcywh")
    mask = loading(preset="mask2former", options={"points": {"count": 16}})
    points = option_of(mask.options, "points", PointOptions)
    keypoints = option_of(mask.options, "keypoints", KeypointOptions)
    plot_box = option_of(mask.options, "plot_box", PlotBoxOptions)
    assert (points.frame, points.pixel, points.count) == ("image", "edges", 16)
    assert keypoints.frame == "image"
    assert (plot_box.frame, plot_box.format) == ("pixels", "xyxy")
    unet = option_of(loading(preset="unet").options, "points", PointOptions)
    assert unet.frame == "plot_area"
    own = loading(presets={"mine": {"points": {"count": 8}}}, preset="mine")
    assert option_of(own.options, "points", PointOptions).count == 8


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


def test_loading_rejects_invalid_values() -> None:
    choices = [{"width": 64, "height": 64}]
    cases: tuple[tuple[Table, str], ...] = (
        ({"preset": "yolo"}, "preset"),
        ({"fields": ["distance", "distance"]}, "fields"),
        ({"fields": "distance"}, "fields"),
        ({"options": {"coordinates": {"frame": "image"}}}, "options.coordinates"),
        ({"options": {"distance": {"radius": None}}}, "options.distance.radius"),
        ({"options": {"distance": {"radius": 0.0}}}, "options.distance.radius"),
        (
            {"options": {"centerline": {"strides": [1, 1]}}},
            "options.centerline.strides",
        ),
        ({"options": {"boxes": {"classes": ["axes", "bar"]}}}, "options.boxes.classes"),
        (
            {"options": {"boxes": {"classes": ["axes", "axes"]}}},
            "options.boxes.classes",
        ),
        ({"options": {"points": {"frame": "screen"}}}, "options.points.frame"),
        (
            {"presets": {"mine": {"binary": {"radius": 1.0}}}},
            "presets.mine.binary.radius",
        ),
        ({"splits": {"test": {"add": ["landmark"]}}}, "splits.test.add"),
        ({"splits": {"test": {"add": ["soft"], "remove": ["soft"]}}}, "splits.test"),
        ({"splits": {"test": {"cache": True}}}, "splits.test.cache"),
        ({"splits": {"predict": {"add": ["soft"]}}}, "splits.predict"),
        ({"geometry": {"weights": [1.0]}}, "geometry.weights"),
        ({"geometry": {"size": {"width": 0, "height": 64}}}, "geometry.size"),
        (
            {"geometry": {"size": {"choices": choices, "weights": [1, 2]}}},
            "geometry.size",
        ),
        (
            {"geometry": {"size": {"choices": choices, "weight": [1]}}},
            "geometry.size.weight",
        ),
        ({"geometry": {"fill": [255, 255, 256]}}, "geometry.fill"),
    )
    for table, key in cases:
        with pytest.raises(ValueError, match=key):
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


def test_detr_boxes_match_a_hand_conversion() -> None:
    context = frame_context((1437, 808))
    corners = np.array([[100.0, 50.0], [300.0, 150.0]])  # source pixels
    output_box = context.transform.to_output(corners).reshape(1, 4)
    detr = option_of(loading(preset="detr").options, "boxes", BoxOptions)
    expected = [200 / 1437, 100 / 808, 200 / 1437, 100 / 808]
    np.testing.assert_allclose(
        encode_boxes(output_box, detr, context)[0], expected, atol=1e-12
    )


def test_frames_round_trip_for_every_option() -> None:
    context = frame_context((1437, 808), canvas=(512, 512))
    points = np.array([[-20.0, 3.5], [100.0, 200.0], [530.0, 600.0]])
    boxes = np.array([[-20.0, 3.5, 100.0, 200.0], [90.0, 80.0, 530.0, 600.0]])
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
        for range_, pixel in product(ranges, pixels):
            options = CoordinateOptions(frame, range_, pixel)
            back = decode_points(
                encode_points(points, options, context), options, context
            )
            np.testing.assert_allclose(back, points, atol=1e-6)
            if frame == "data":
                continue
            for fmt in get_args(BoxFormat.__value__):
                box_options = PlotBoxOptions(frame, range_, pixel, fmt)
                back = decode_boxes(
                    encode_boxes(boxes, box_options, context), box_options, context
                )
                np.testing.assert_allclose(back, boxes, atol=1e-6)
    plot = encode_points(
        points, CoordinateOptions("plot_area", "unit", "edges"), context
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
    with pytest.raises(ValueError, match="options.keypoints.range"):
        loading(options={"keypoints": {"frame": "pixels", "range": "signed"}})


def test_coordinate_options_are_checked_at_load() -> None:
    for name in ("unet", "detr", "plain_detr", "mask2former"):
        loading(preset=name)
    data = loading(options={"keypoints": {"frame": "data"}})
    assert option_of(data.options, "keypoints", KeypointOptions).frame == "data"
    mine = {"mine": {"keypoints": {"frame": "centered", "pixel": "centers"}}}
    cases: tuple[tuple[Table, str], ...] = (
        (
            {"options": {"keypoints": {"frame": "data", "range": "signed"}}},
            "options.keypoints.range",
        ),
        ({"options": {"points": {"pixel": "centers"}}}, "options.points.pixel"),
        ({"options": {"boxes": {"frame": "data"}}}, "options.boxes.frame"),
        ({"options": {"plot_box": {"frame": "data"}}}, "options.plot_box.frame"),
        ({"presets": mine, "preset": "mine"}, "options.keypoints.pixel"),
    )
    for table, key in cases:
        with pytest.raises(ValueError, match=key):
            Loading.load(table=table)
