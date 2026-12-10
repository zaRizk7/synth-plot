"""Check the loader definition through Loading.load and the packaged defaults."""

from pathlib import Path

import pytest
from loading_support import loading

from synth_plot.config.types import Table
from synth_plot.loading import Loading, Size
from synth_plot.loading.definition import (
    BOX_CLASSES,
    BoxOptions,
    KeypointOptions,
    MapOptions,
    PlotBoxOptions,
    PointOptions,
    option_of,
)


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
