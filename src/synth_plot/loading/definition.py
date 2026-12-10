"""Load the loader definition: fields, geometry, field options, and split changes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Unpack

from msgspec import Struct, to_builtins
from msgspec.structs import fields as struct_fields
from msgspec.structs import replace

from ..config.loader import (
    command_line_overlay,
    decode_record,
    merge_tables,
    read_overlay,
)
from ..config.types import Table
from ..utils.digest import identity_digest
from ..utils.resources import bundled_toml
from ..utils.serialization import require_finite
from .types import (
    _Add,
    _Align,
    _Choose,
    _Classes,
    _Clip,
    _Count,
    _Empty,
    _Fields,
    _Fill,
    _Format,
    _Frame,
    _Geometry,
    _Height,
    _Links,
    _Mode,
    _Options,
    _PadMultiple,
    _Pixel,
    _Preset,
    _Radius,
    _Range,
    _Remove,
    _Sigma,
    _Sizes,
    _Source,
    _SplitGeometry,
    _Splits,
    _Steps,
    _Strides,
    _Threshold,
    _Weights,
    _Width,
)

if TYPE_CHECKING:
    from ..dataset import Dataset
    from ..sample.records import Sample
    from ..torch.loader import Loader, LoaderOptions
    from .prepare import Item

INK_FIELDS: tuple[str, ...] = (
    "binary",
    "semantic",
    "instance",
    "panoptic",
    "amodal",
    "multilabel",
    "visible_multilabel",
    "coverage",
    "visible_coverage",
    "occluded_coverage",
    "soft",
    "ambiguous",
)
FLOAT_INK_FIELDS = frozenset(
    {"coverage", "visible_coverage", "occluded_coverage", "soft"}
)
PATH_FIELDS: tuple[str, ...] = (
    "centerline",
    "distance",
    "offset",
    "tangent",
    "field_instance",
    "affinity",
    "landmark_heatmap",
)
RECORD_FIELDS: tuple[str, ...] = (
    "keypoints",
    "points",
    "boxes",
    "plot_box",
    "coordinates",
)
SERIES_MAPS: frozenset[str] = frozenset(
    {
        "coverage",
        "visible_coverage",
        "occluded_coverage",
        "amodal",
        "multilabel",
        "visible_multilabel",
        "centerline",
        "landmark_heatmap",
    }
)
BOX_CLASSES: tuple[str, ...] = (
    "axes",
    "title",
    "x_label",
    "y_label",
    "annotation",
    "x_tick_label",
    "y_tick_label",
    "legend",
    "legend_entry",
    "legend_sample",
)
NORMALIZED_FRAMES: tuple[str, ...] = ("image", "canvas", "plot_area", "centered")
GRID_FRAMES: tuple[str, ...] = ("pixels", "source_pixels", "image", "canvas")
_FIELDS = (*INK_FIELDS, *PATH_FIELDS, *RECORD_FIELDS)
_DEFAULTS = bundled_toml("configs/default/loading.toml")
_SHARED_DEFAULTS = {key: value for key, value in _DEFAULTS.items() if key != "options"}


class Size(Struct, frozen=True):
    """Output image size."""

    width: _Width
    height: _Height


class Geometry(Struct, frozen=True):
    """Placement of each chart in the output image and the sizes to choose from."""

    mode: _Mode
    size: _Sizes[Size]
    weights: _Weights
    choose: _Choose
    align: _Align
    pad_multiple: _PadMultiple
    fill: _Fill

    def __post_init__(self) -> None:
        """Check that every size has one weight.

        Raises:
            ValueError: The sizes and weights differ in length.
        """
        if len(self.size) != len(self.weights):
            raise ValueError("Geometry needs one weight per size")


class MapOptions(Struct, frozen=True):
    """Options of one dense field. Options that do not apply are None."""

    strides: _Strides
    threshold: _Threshold
    radius: _Radius
    steps: _Steps
    sigma: _Sigma
    empty: _Empty


class CoordinateOptions(Struct, frozen=True):
    """Frame and conventions of the coordinates in one record field."""

    frame: _Frame
    range: _Range
    pixel: _Pixel


class PointOptions(CoordinateOptions, frozen=True):
    """Coordinates and sampling of the per-series points."""

    count: _Count
    links: _Links
    source: _Source


class KeypointOptions(CoordinateOptions, frozen=True):
    """Coordinates of the path keypoints."""


class BoxOptions(CoordinateOptions, frozen=True):
    """Coordinates, classes, and layout of the chart element boxes."""

    classes: _Classes
    format: _Format
    clip: _Clip


class PlotBoxOptions(CoordinateOptions, frozen=True):
    """Coordinates and layout of the plot area box."""

    format: _Format


type Options = MapOptions | KeypointOptions | PointOptions | BoxOptions | PlotBoxOptions


def option_of[T](options: Mapping[str, Options], name: str, kind: type[T]) -> T:
    """Return one field's options as the class its consumer expects.

    Args:
        options: Field options by field name, as in `Loading.options`.
        name: Field name.
        kind: Options class that the caller expects.

    Returns:
        The field's options.

    Raises:
        KeyError: The field has no options.
        TypeError: The field's options are another class.
    """
    if name not in options:
        raise KeyError(f"options.{name} is not set")
    value = options[name]
    if not isinstance(value, kind):
        raise TypeError(
            f"options.{name} is {type(value).__name__}, not {kind.__name__}"
        )
    return value


def check_coordinates(options: CoordinateOptions, path: str, *, boxes: bool) -> None:
    """Check that a frame takes the range, the pixel convention, and the record.

    Only normalized frames take a signed range. Only frames that count pixels
    take pixel centres. Boxes have no data frame.

    Args:
        options: Coordinate options of one record field.
        path: Key of the field's options, used in messages.
        boxes: The field holds boxes.

    Raises:
        ValueError: The frame does not take the range or the pixel convention,
            or boxes use the data frame. The message names the key.
    """
    frame = options.frame
    if options.range != "unit" and frame not in NORMALIZED_FRAMES:
        raise ValueError(
            f"{path}.range = {options.range!r} applies only to the "
            f"{', '.join(NORMALIZED_FRAMES)} frames, not {frame!r}"
        )
    if options.pixel != "edges" and frame not in GRID_FRAMES:
        raise ValueError(
            f"{path}.pixel = {options.pixel!r} applies only to the "
            f"{', '.join(GRID_FRAMES)} frames, not {frame!r}"
        )
    if boxes and frame == "data":
        raise ValueError(f"{path}.frame = 'data' does not apply to boxes")


class SplitOverride(Struct, frozen=True):
    """Changes that one named split makes to the shared definition."""

    add: _Add
    remove: _Remove
    geometry: _SplitGeometry[Geometry]


_MAP_KEYS: dict[str, frozenset[str]] = {
    **dict.fromkeys(INK_FIELDS, frozenset({"strides", "threshold"})),
    **dict.fromkeys(FLOAT_INK_FIELDS, frozenset({"strides"})),
    "centerline": frozenset({"strides"}),
    **dict.fromkeys(
        ("distance", "offset", "tangent", "field_instance"),
        frozenset({"strides", "radius"}),
    ),
    "affinity": frozenset({"strides", "radius", "steps"}),
    "landmark_heatmap": frozenset({"strides", "sigma", "empty"}),
}
_RECORD_OPTIONS: dict[
    str, type[KeypointOptions | PointOptions | BoxOptions | PlotBoxOptions]
] = {
    "keypoints": KeypointOptions,
    "points": PointOptions,
    "boxes": BoxOptions,
    "plot_box": PlotBoxOptions,
}
_OPTION_KEYS: dict[str, frozenset[str]] = _MAP_KEYS | {
    name: frozenset(field.name for field in struct_fields(record))
    for name, record in _RECORD_OPTIONS.items()
}
_TOP_KEYS = frozenset({"fields", "geometry", "options", "splits", "preset", "presets"})
_GEOMETRY_KEYS = frozenset(field.name for field in struct_fields(Geometry)) - {
    "weights"
}
_SPLIT_KEYS = frozenset(field.name for field in struct_fields(SplitOverride))


class Loading(Struct, frozen=True):
    """Fields, geometry, and options that turn stored charts into training targets.

    Build it with `Loading.load`, which applies the packaged defaults.
    """

    fields: _Fields
    geometry: _Geometry[Geometry]
    options: _Options[Options]
    splits: _Splits[SplitOverride]
    preset: _Preset

    @classmethod
    def load(
        cls,
        *overlays: str | Path,
        table: Table | None = None,
        settings: Sequence[str] = (),
    ) -> Loading:
        """Read a definition from overlays on top of the packaged defaults.

        Overlays merge in order: the packaged defaults, the files, `table`,
        then `settings`. Tables merge, while arrays and each geometry `size`
        replace the earlier value whole. Field options merge in order: the
        packaged defaults, the preset, then the user's `options`.

        Args:
            *overlays: Paths of TOML or JSON overlays, from lowest to highest
                priority.
            table: Definition as a plain table, applied after the files.
            settings: Dotted `key=value` overrides applied last.

        Returns:
            The resolved definition.

        Raises:
            ValueError: A key is unknown or does not apply to its field, a
                field is unsupported, or a value is invalid. The message names
                the key.
            OSError: An overlay file cannot be read.
        """
        document: Table = {}
        for filename in overlays:
            path = Path(filename)
            document = _merge(document, read_overlay(path), str(path))
        if table is not None:
            document = _merge(document, table, "table")
        for setting in settings:
            document = _merge(document, command_line_overlay(setting), "--set")
        return _resolve(document)

    def fingerprint(self) -> str:
        """Return a digest of the resolved definition.

        Returns:
            A stable hexadecimal digest that changes with any setting.
        """
        return identity_digest(to_builtins(self))

    def split_fields(self, split: str) -> tuple[str, ...]:
        """Return the fields that one split loads.

        Args:
            split: Split name. `predict` loads no fields.

        Returns:
            The shared fields without the split's removals, then its additions.
        """
        if split == "predict":
            return ()
        override = self.splits.get(split)
        if override is None:
            return self.fields
        kept = tuple(name for name in self.fields if name not in override.remove)
        return kept + tuple(name for name in override.add if name not in kept)

    def split_geometry(self, split: str) -> Geometry:
        """Return the geometry that one split uses.

        Args:
            split: Split name. `train` uses every size. Other splits use the
                first size unless their own geometry sets `size`.

        Returns:
            The split's geometry.
        """
        override = self.splits.get(split)
        if override is not None and override.geometry is not None:
            return override.geometry
        return self.geometry if split == "train" else _first_size(self.geometry)

    def prepare(
        self,
        sample: Sample,
        *,
        split: str,
        size: int | None = None,
        index: int | None = None,
    ) -> Item:
        """Place a chart and build the fields that a split loads.

        Args:
            sample: Chart to load.
            split: Split name. `predict` loads only the image, `valid`, and
                the placement.
            size: Index into the split's geometry sizes. None draws it by the
                chart's identity with the geometry's `choose` rule.
            index: Index of the chart in its dataset, kept in `Item.source`.

        Returns:
            The placed chart with each requested field at each of its strides,
            the series slots, and the records in output pixels.
        """
        from .prepare import prepare

        return prepare(self, sample, split=split, size=size, index=index)

    def encode(
        self, item: Item, *, split: str, canvas: tuple[int, int] | None = None
    ) -> dict[str, object]:
        """Convert an item's records to the frames and formats of a split's fields.

        Args:
            item: Chart prepared for a split that loads these records.
            split: Split name.
            canvas: Padded batch width and height, needed by the `canvas` frame.

        Returns:
            The record fields that the split loads, keyed by name.
        """
        from .prepare import encode

        return encode(self, item, split=split, canvas=canvas)

    def loader(
        self, dataset: Dataset[Sample], **options: Unpack[LoaderOptions]
    ) -> Loader:
        """Build a PyTorch loader of the dataset's split in one call.

        It needs the torch extra, which only this method imports. The loader
        shuffles only the `train` split and yields one padded `Batch` per
        step.

        Args:
            dataset: Charts of one split. Its `split` selects the fields and
                geometry.
            **options: `batch_size`, then the options of
                `synth_plot.torch.loader.build_loader`, such as `workers`,
                `seed`, and `drop_last`.

        Returns:
            A `DataLoader` subclass with `set_epoch` and `describe`.
        """
        from ..torch.loader import build_loader

        return build_loader(self, dataset, **options)


def _first_size(geometry: Geometry) -> Geometry:
    """Keep only the first size of a geometry.

    Returns:
        The geometry with one size of weight one.
    """
    return replace(geometry, size=geometry.size[:1], weights=(1.0,))


def _whole_size(geometry: Table) -> Table:
    """Mark a geometry table's size to replace an earlier size whole.

    Returns:
        The geometry with a replace flag on a size table.
    """
    size = geometry.get("size")
    return (
        geometry | {"size": size | {"replace": True}}
        if isinstance(size, dict)
        else geometry
    )


def _merge(base: Table, overlay: Table, path: str) -> Table:
    """Merge a definition overlay, replacing each geometry size whole.

    Returns:
        The merged definition table.
    """
    marked = overlay.copy()
    geometry = marked.get("geometry")
    if isinstance(geometry, dict):
        marked["geometry"] = _whole_size(geometry)
    splits = marked.get("splits")
    if isinstance(splits, dict):
        marked["splits"] = {
            name: split | {"geometry": _whole_size(split["geometry"])}
            if isinstance(split, dict) and isinstance(split.get("geometry"), dict)
            else split
            for name, split in splits.items()
        }
    return merge_tables(base, marked, path)


def _table(value: object, path: str) -> Table:
    """Check that a value is a table.

    Returns:
        The value.

    Raises:
        ValueError: The value is not a table.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a table")
    return value


def _resolve(user: Table) -> Loading:
    """Apply the user definition to the packaged defaults and validate it.

    Returns:
        The resolved definition.

    Raises:
        ValueError: A key or value is invalid. The message names the key.
    """
    if extra := user.keys() - _TOP_KEYS:
        raise ValueError(f"Unknown loading key {sorted(extra)[0]}")
    shared = {key: value for key, value in user.items() if key != "options"}
    document = _merge(_SHARED_DEFAULTS, shared, "loading")
    preset, preset_options = _preset(document)
    options = merge_tables(
        merge_tables(_DEFAULTS["options"], preset_options, f"presets.{preset}"),
        _table(user.get("options", {}), "options"),
        "options",
    )
    _check_option_keys(options, "options")
    geometry = _table(document["geometry"], "geometry")
    splits = _table(document.get("splits", {}), "splits")
    loading = Loading(
        _names(document["fields"], "fields"),
        _decode_geometry(geometry, "geometry"),
        {
            name: _decode_options(name, values, f"options.{name}")
            for name, values in options.items()
        },
        {
            name: _decode_split(name, values, geometry)
            for name, values in splits.items()
        },
        preset,
    )
    require_finite(to_builtins(loading), "Loader settings must be finite numbers")
    return loading


def _preset(document: Table) -> tuple[str | None, Table]:
    """Check every preset and select the requested one.

    Returns:
        The preset name, or None, and the field options it sets.

    Raises:
        ValueError: A preset sets an option that does not apply, or the
            requested preset does not exist.
    """
    presets = _table(document["presets"], "presets")
    for name, values in presets.items():
        _check_option_keys(values, f"presets.{name}")
    preset = document.get("preset")
    if preset is None:
        return None, {}
    if not isinstance(preset, str) or preset not in presets:
        raise ValueError(f"preset must be one of {', '.join(presets)}, got {preset!r}")
    return preset, _table(presets[preset], f"presets.{preset}")


def _names(value: object, path: str) -> tuple[str, ...]:
    """Check a list of distinct, supported field names.

    Returns:
        The field names in order.

    Raises:
        ValueError: The value is not a list of names, or names an unknown
            field or a field twice.
    """
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{path} must be an array of field names")
    for name in value:
        if name not in _FIELDS:
            raise ValueError(
                f"{path}: unknown field {name!r}. Supported fields: {', '.join(_FIELDS)}"
            )
    if len(set(value)) < len(value):
        raise ValueError(f"{path} names a field twice")
    return tuple(value)


def _check_option_keys(value: object, path: str) -> None:
    """Check that each field takes options and each option applies to it.

    Raises:
        ValueError: A field takes no options or an option does not apply.
    """
    for name, options in _table(value, path).items():
        allowed = _OPTION_KEYS.get(name)
        if allowed is None:
            raise ValueError(
                f"Unknown loading key {path}.{name}: {name} takes no options"
            )
        if extra := _table(options, f"{path}.{name}").keys() - allowed:
            raise ValueError(
                f"{path}.{name}.{sorted(extra)[0]} does not apply to {name}"
            )


def _decode_options(name: str, values: object, path: str) -> Options:
    """Decode the options of one field.

    Returns:
        The typed options of the field.

    Raises:
        ValueError: An option is missing or invalid, or the coordinate
            options do not apply together.
    """
    table = _table(values, path)
    record = _RECORD_OPTIONS.get(name)
    if record is not None:
        options = decode_record(record, table, path)
        boxes = isinstance(options, (BoxOptions, PlotBoxOptions))
        check_coordinates(options, path, boxes=boxes)
        if isinstance(options, BoxOptions):
            _check_classes(options.classes, f"{path}.classes")
        return options
    if missing := sorted(key for key in _MAP_KEYS[name] if table.get(key) is None):
        raise ValueError(f"{path}.{missing[0]} must be set")
    empty = dict.fromkeys(field.name for field in struct_fields(MapOptions))
    map_options = decode_record(MapOptions, empty | table, path)
    if len(set(map_options.strides)) < len(map_options.strides):
        raise ValueError(f"{path}.strides lists a stride twice")
    return map_options


def _check_classes(classes: tuple[str, ...], path: str) -> None:
    """Check that box classes are distinct members of the vocabulary.

    Raises:
        ValueError: A class is unknown or listed twice.
    """
    for name in classes:
        if name not in BOX_CLASSES:
            raise ValueError(
                f"{path}: unknown box class {name!r}. Use {', '.join(BOX_CLASSES)}"
            )
    if len(set(classes)) < len(classes):
        raise ValueError(f"{path} lists a class twice")


def _decode_geometry(values: Table, path: str) -> Geometry:
    """Decode a geometry table and expand its size grammar.

    A size is one table, a list of tables chosen uniformly, or a table of
    `choices` and `weights`. The weights are normalized to sum to one.

    Returns:
        The typed geometry.

    Raises:
        ValueError: A key is unknown or a value is invalid.
    """
    if extra := values.keys() - _GEOMETRY_KEYS:
        raise ValueError(f"Unknown loading key {path}.{sorted(extra)[0]}")
    size = values.get("size")
    if isinstance(size, dict) and "choices" in size:
        if extra := size.keys() - {"choices", "weights"}:
            raise ValueError(f"Unknown loading key {path}.size.{sorted(extra)[0]}")
        choices = size["choices"]
        count = len(choices) if isinstance(choices, list) else 0
        weights = size.get("weights", [1.0] * count)
        if not isinstance(weights, list) or len(weights) != count:
            raise ValueError(f"{path}.size.weights needs one weight per choice")
    else:
        choices = size if isinstance(size, list) else [size]
        weights = [1.0] * len(choices)
    geometry = decode_record(
        Geometry, values | {"size": choices, "weights": weights}, path
    )
    total = math.fsum(geometry.weights)
    if not math.isfinite(total):
        raise ValueError(f"{path}.size.weights must be finite")
    return replace(
        geometry, weights=tuple(weight / total for weight in geometry.weights)
    )


def _decode_split(name: str, values: object, geometry: Table) -> SplitOverride:
    """Decode the changes of one named split.

    Returns:
        The split's fields to add and remove, and its geometry if it sets one.

    Raises:
        ValueError: A key is unknown, a field is invalid, or the predict split
            changes fields.
    """
    path = f"splits.{name}"
    table = _table(values, path)
    if extra := table.keys() - _SPLIT_KEYS:
        raise ValueError(f"Unknown loading key {path}.{sorted(extra)[0]}")
    add = _names(table.get("add", []), f"{path}.add")
    remove = _names(table.get("remove", []), f"{path}.remove")
    if both := set(add) & set(remove):
        raise ValueError(f"{path} both adds and removes {sorted(both)[0]}")
    if name == "predict" and (add or remove):
        raise ValueError(f"{path} loads no fields and takes only geometry")
    if "geometry" not in table:
        return SplitOverride(add, remove, None)
    override = _table(table["geometry"], f"{path}.geometry")
    merged = merge_tables(geometry, _whole_size(override), f"{path}.geometry")
    resolved = _decode_geometry(merged, f"{path}.geometry")
    if name != "train" and "size" not in override:
        resolved = _first_size(resolved)
    return SplitOverride(add, remove, resolved)
