"""Load the loader definition: fields, geometry, field options, and split changes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Never, Unpack

from msgspec import Struct, to_builtins
from msgspec.structs import fields as struct_fields
from msgspec.structs import force_setattr, replace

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
from . import types as field_types
from .types import EncodedField, Options

if TYPE_CHECKING:
    from ..dataset import Dataset
    from ..sample.records import Sample
    from ..torch.loader import Loader
    from ..torch.types import LoaderOptions
    from .records import Item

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
MASK_INSTANCE_FIELDS = SERIES_MAPS - {"landmark_heatmap"}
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

    width: field_types._Width
    height: field_types._Height


class Geometry(Struct, frozen=True):
    """Placement of each chart in the output image and the sizes to choose from."""

    mode: field_types._Mode
    size: field_types._Sizes[Size]
    weights: field_types._Weights
    choose: field_types._Choose
    align: field_types._Align
    pad_multiple: field_types._PadMultiple
    fill: field_types._Fill

    def __post_init__(self) -> None:
        """Check that every size has one weight.

        Raises:
            ValueError: The sizes and weights differ in length. The message
                names `geometry.size.weights` and both counts.
        """
        if len(self.size) != len(self.weights):
            raise ValueError(
                "geometry.size.weights needs one weight per size, got "
                f"{len(self.size)} sizes and {len(self.weights)} weights"
            )


class MapOptions(Struct, frozen=True):
    """Options of one dense field. Options that do not apply are None."""

    strides: field_types._Strides
    threshold: field_types._Threshold
    radius: field_types._Radius
    steps: field_types._Steps
    sigma: field_types._Sigma
    empty: field_types._Empty

    @property
    def levels(self) -> tuple[int, ...]:
        """The strides to build, in request order.

        Returns:
            The one stride of an integer `strides`, or the array of strides.
        """
        return (self.strides,) if isinstance(self.strides, int) else self.strides


class CoordinateOptions(Struct, frozen=True):
    """Frame and conventions of the coordinates in one record field."""

    frame: field_types._Frame
    range: field_types._Range
    pixel: field_types._Pixel


class PointOptions(CoordinateOptions, frozen=True):
    """Coordinates and sampling of the per-series points."""

    count: field_types._Count
    links: field_types._Links
    source: field_types._Source


class KeypointOptions(CoordinateOptions, frozen=True):
    """Coordinates of the path keypoints."""


class BoxOptions(CoordinateOptions, frozen=True):
    """Coordinates, classes, and layout of the chart element boxes."""

    classes: field_types._Classes
    format: field_types._Format
    clip: field_types._Clip


class PlotBoxOptions(CoordinateOptions, frozen=True):
    """Coordinates and layout of the plot area box."""

    format: field_types._Format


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


def required_option[T](value: T | None, name: str, key: str) -> T:
    """Return a field option that the field requires.

    Args:
        value: The option's value, None when it is not set.
        name: Field name, used in the message.
        key: Option name, used in the message.

    Returns:
        The value.

    Raises:
        ValueError: The option is not set.
    """
    if value is None:
        raise ValueError(f"options.{name}.{key} is not set")
    return value


def check_coordinates(options: CoordinateOptions, path: str, *, boxes: bool) -> None:
    """Check that a frame takes the range, the pixel convention, and the record.

    Only normalized frames take a signed range. Only frames that count pixels
    take pixel centers. Boxes have no data frame.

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

    add: field_types._Add
    remove: field_types._Remove
    geometry: field_types._SplitGeometry[Geometry]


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
_TOP_KEYS = frozenset({"fields", "geometry", "options", "splits"})
_GEOMETRY_KEYS = frozenset(field.name for field in struct_fields(Geometry)) - {
    "weights"
}
_SPLIT_KEYS = frozenset(field.name for field in struct_fields(SplitOverride))


class ReadOnlyDict[K, V](dict[K, V]):
    """A dict whose methods reject a change after it is built.

    It stays a dict, so `to_builtins` and the fingerprint read it as one, and
    it pickles through its items. The guard stops an accidental change that
    would leave a cached fingerprint stale: assignment, deletion, the mutating
    methods, and a second `__init__`. A deliberate `dict.__setitem__(table,
    ...)` bypasses the subclass and is out of scope.
    """

    __slots__ = ("_built",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Fill the dict once.

        Raises:
            TypeError: The dict was already built.
        """
        if hasattr(self, "_built"):
            self._reject()
        super().__init__(*args, **kwargs)
        self._built = True

    def _reject(self, *args: Any, **kwargs: Any) -> Never:
        """Refuse a change.

        Raises:
            TypeError: Always.
        """
        raise TypeError(f"{type(self).__name__} is read-only")

    __setitem__ = __delitem__ = __ior__ = _reject
    clear = pop = popitem = setdefault = update = _reject

    def __reduce__(self) -> tuple[type[ReadOnlyDict[K, V]], tuple[dict[K, V]]]:
        """Rebuild the dict from its items, because a change would raise.

        Returns:
            The class and its items.
        """
        return type(self), (dict(self),)


class Loading(Struct, frozen=True):
    """Fields, geometry, and options that turn stored charts into training targets.

    Build it with `Loading.load`, which applies the packaged defaults. The
    `options` and `splits` tables are read-only, because the fingerprint
    covers them. Load a new definition to change them.
    """

    fields: field_types._Fields
    geometry: field_types._Geometry[Geometry]
    options: field_types._Options[Options]
    splits: field_types._Splits[SplitOverride]

    def __post_init__(self) -> None:
        """Make the `options` and `splits` tables read-only."""
        for name in ("options", "splits"):
            force_setattr(self, name, ReadOnlyDict(getattr(self, name)))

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
        packaged defaults, then the user's `options`.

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

        Raises:
            ValueError: The chart lacks the stored data that a requested field
                needs, and the message names the field and the profile setting
                that stores it. A series path has no coverage slot, the
                coverage map and the curve provenance disagree on the series
                count, or `size` is not an index into the split's sizes.
        """
        from .prepare import prepare

        return prepare(self, sample, split=split, size=size, index=index)

    def encode(
        self, item: Item, *, split: str, canvas: tuple[int, int] | None = None
    ) -> dict[str, EncodedField]:
        """Convert an item's records to the frames and formats of a split's fields.

        Args:
            item: Chart prepared for a split that loads these records.
            split: Split name.
            canvas: Padded batch width and height, needed by the `canvas` frame.

        Returns:
            The record fields that the split loads, keyed by name.

        Raises:
            ValueError: The item holds no record or chart geometry for a field
                that the split loads, such as an item prepared for `predict`.
                A frame needs a `canvas` or a plot box that is missing, or a
                normalized frame with `pixel = "centers"` meets an axis of one
                pixel. The message starts with the field name.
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

    Args:
        geometry: A decoded geometry with at least one size.

    Returns:
        The geometry with one size of weight one.
    """
    return replace(geometry, size=geometry.size[:1], weights=(1.0,))


def _whole_size(geometry: Table) -> Table:
    """Mark a geometry table's size to replace an earlier size whole.

    Args:
        geometry: A geometry table from an overlay. Its `size` may be a table,
            a list of tables, or a table of `choices` and `weights`.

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

    Args:
        base: Table of lower priority, such as the packaged defaults or the
            overlays merged before this one.
        overlay: Table of higher priority. Arrays and each geometry `size`,
            shared or in a split, replace the base value.
        path: Origin of the overlay, such as a file path, `table`, or
            `--set`, which starts a merge error.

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

    Args:
        value: Value read from a definition table.
        path: Dotted key path of the value, such as `options.binary`, which
            starts the error.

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

    The shared defaults and the `options` defaults come from the packaged
    `loading.toml`. A field's options merge onto its own defaults.

    Args:
        user: The merged overlays as one table, without the packaged defaults.

    Returns:
        The resolved definition.

    Raises:
        ValueError: A key or value is invalid. The message names the key.
    """
    if extra := user.keys() - _TOP_KEYS:
        raise ValueError(f"Unknown loading key {sorted(extra)[0]}")
    shared = {key: value for key, value in user.items() if key != "options"}
    document = _merge(_SHARED_DEFAULTS, shared, "loading")
    options = merge_tables(
        _DEFAULTS["options"], _table(user.get("options", {}), "options"), "options"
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
    )
    require_finite(to_builtins(loading), "Loader settings must be finite numbers")
    return loading


def _names(value: object, path: str) -> tuple[str, ...]:
    """Check a list of distinct, supported field names.

    Args:
        value: Value of a `fields`, `add`, or `remove` key.
        path: Dotted key path of the value, which starts the error.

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

    Args:
        value: The merged `options` table, with the packaged defaults and the
            user's tables, keyed by field name.
        path: Dotted key path of the table, which is `options`.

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

    Args:
        name: Field name, which selects the option class.
        values: The field's merged option table, with its packaged defaults
            under the user's values.
        path: Dotted key path of the table, such as `options.binary`, which
            starts each error.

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
    if len(set(map_options.levels)) < len(map_options.levels):
        raise ValueError(f"{path}.strides lists a stride twice")
    return map_options


def _check_classes(classes: tuple[str, ...], path: str) -> None:
    """Check that box classes are distinct members of the vocabulary.

    Args:
        classes: Class names requested for the `boxes` field.
        path: Dotted key path of the `classes` array, which starts the error.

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

    Args:
        values: A geometry table that already holds the packaged defaults
            under the user's values.
        path: Dotted key path of the table, `geometry` or
            `splits.<name>.geometry`, which starts each error.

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
        if not isinstance(weights, list):
            raise ValueError(
                f"{path}.size.weights must be an array with one weight per "
                f"choice, got {type(weights).__name__} {weights!r} for "
                f"{count} choices"
            )
        if len(weights) != count:
            raise ValueError(
                f"{path}.size.weights needs one weight per choice, got "
                f"{count} choices and {len(weights)} weights"
            )
    else:
        choices = size if isinstance(size, list) else [size]
        weights = [1.0] * len(choices)
    geometry = decode_record(
        Geometry, values | {"size": choices, "weights": weights}, path
    )
    try:
        total = math.fsum(geometry.weights)
    except OverflowError:
        raise ValueError(f"{path}.size.weights must have a finite sum") from None
    if not math.isfinite(total):
        raise ValueError(f"{path}.size.weights must be finite")
    return replace(
        geometry, weights=tuple(weight / total for weight in geometry.weights)
    )


def _decode_split(name: str, values: object, geometry: Table) -> SplitOverride:
    """Decode the changes of one named split.

    Args:
        name: Split name.
        values: The split's table from `splits`, with `add`, `remove`, and
            `geometry` keys.
        geometry: The shared geometry table, with the packaged defaults. A
            split's own `geometry` merges onto it.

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
