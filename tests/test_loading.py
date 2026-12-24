"""Check the loader definition, placement, coordinate frames, and items."""

import copy
import math
import pickle
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from loading_support import loading
from msgspec.structs import replace

from synth_plot import Dataset, Generator, write_dataset
from synth_plot.config.types import Table
from synth_plot.loading import Loading, Size
from synth_plot.loading.definition import (
    BOX_CLASSES,
    BoxOptions,
    Geometry,
    KeypointOptions,
    MapOptions,
    PlotBoxOptions,
    PointOptions,
    option_of,
)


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


@pytest.mark.parametrize("name", ("binary", "distance", "landmark_heatmap"))
@pytest.mark.parametrize(
    "strides",
    (0, -1, [], [1, 1], [1, 0], 1.5, [1, 2.5], "8", True, [True], None),
    ids=repr,
)
def test_strides_reject_invalid_values(name: str, strides: object) -> None:
    with pytest.raises(ValueError, match=re.escape(f"options.{name}.strides")):
        loading(options={name: {"strides": strides}})
